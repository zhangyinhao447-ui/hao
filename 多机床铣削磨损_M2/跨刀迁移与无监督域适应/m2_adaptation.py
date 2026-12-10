"""Numeric-only transductive adaptation of the original M2 mean and Tucker readouts."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
ROOT = M2.parent
sys.path.insert(0, str(M2 / "Tucker真实样本对照"))
import run_tucker as previous
from run_tucker import exp
sys.path.insert(0, str(ROOT / "多机床铣削磨损_M1" / "三均值原分类器成对增强"))
import mean_readout
from feature_adaptation import CoralAdapter
from class_preserving_adaptation import feature_graph, refine_soft_labels, select_joint_pseudo, bounded_conditional_shift
from svm_score_tools import soft_scores
from adaptation_matched_study import ALIGN, STAGE, CANDIDATES

TEACHER_ALPHA = .5
IDENTITY = "identity__none"


@dataclass
class Source:
    mean: np.ndarray
    core: np.ndarray
    y: np.ndarray
    tool: np.ndarray
    run: np.ndarray
    weights: np.ndarray
    main_spec: dict
    kernel: tuple
    decoder: str
    rules: dict


def represent(source_meta, source_mean, source_tensor, source_process, target_mean, target_tensor, spec):
    """StateTensors gets labels, source-tool IDs, processing conditions and order for source rows only."""
    n = len(source_meta)
    local = SimpleNamespace(meta=source_meta[["stage_code","tool","run"]].reset_index(drop=True),
                            m=np.concatenate([source_mean,target_mean]),
                            tensor=np.concatenate([source_tensor,target_tensor]), q=source_process)
    projector = exp.state.StateTensors(local,np.arange(n),np.arange(n,n+len(target_mean)),spec["config"])
    choice = spec["choices"]["choices"]["state"]
    fit = projector.readouts(choice["energy"],[choice["power"]])[choice["power"]]
    power, decoder = choice["aux"]
    gain = exp.sparse.aux_scale(fit.x[:,3:],fit.y,fit.tool,power)
    source = Source(source_mean, fit.x[:,3:]*gain, fit.y,fit.tool,fit.run, fit.w,
                    spec["choices"]["main"], fit.aux_key,decoder,exp.direction.decode(spec["gate_tucker"]["routes"]))
    return source, target_mean, fit.v[:,3:]*gain


def mean_scores(source, real, target, keep, pseudo, mass):
    args = dict(m=real,v=target,y=source.y,tool=source.tool,run=source.run,spec=source.main_spec)
    frac = source.main_spec["ordinal_fraction"]
    out = np.zeros((len(target),3))
    if frac:
        out += frac * mean_readout.ordinal_scores(args,target[keep],pseudo,mass,False)
    if frac < 1.:
        out += (1.-frac) * mean_readout.rbf_scores(args,target[keep],pseudo,mass)
    return out


def decisions(source, moved_mean, moved_core, target_mean, target_core, keep, pseudo, mass):
    main = mean_scores(source,moved_mean,target_mean,keep,pseudo,mass)
    extra = dict(x=target_core[keep],y=pseudo,w=mass) if len(keep) else None
    classifier = mean_readout.CoreSVM(moved_core,source.y,source.weights,*source.kernel,fake=extra)
    aux = np.tanh(exp.sparse.decode(exp.sparse.pairwise(classifier,target_core),source.decoder))
    # The source-only metric gain is already in these coordinates. Each voter is a real source slice.
    fit = SimpleNamespace(x=np.column_stack([moved_mean,moved_core]),y=source.y,tool=source.tool)
    support = exp.gate.RealCoreSupport(fit,(0.,source.decoder))
    votes = exp.dg.donor_votes(support,target_core)
    fused, _, _ = exp.dg.Evidence(main,aux,votes).predict(source.rules)
    return main, aux, fused


def anonymous_order(mean, core):
    # Data1 uses stable sorting to break ties in graph neighbors and pseudo-label confidence.
    # Feature-only keys make that ordering independent of file names and acquisition chronology.
    rows = np.ascontiguousarray(np.column_stack([mean,core]), dtype="<f8")
    keys = [sha256(r.tobytes()).digest() for r in rows]
    return np.asarray(sorted(range(len(keys)), key=keys.__getitem__), dtype=int)


def adapt(source, target_mean, target_core):
    """No target labels, file names, order, tool identifiers or tool path are inputs."""
    assert len(target_mean)==len(target_core) and target_mean.shape[1]==3
    perm = anonymous_order(target_mean,target_core)
    restore = np.argsort(perm)
    target_mean, target_core = target_mean[perm], target_core[perm]
    mean_norm = StandardScaler().fit(source.mean)
    zm, zt = (mean_norm.transform(m.astype(np.float64)) for m in (source.mean,target_mean))
    empty = np.empty(0,dtype=int)
    outcomes, traces = {}, {}
    for name, alignment in ALIGN.items():
        if name=="identity":
            aligned_z, aligned_core, aligned_mean = zm, source.core, source.mean
        else:
            aligned_z = CoralAdapter(**alignment).fit(zm,zt).transform_source(zm)
            aligned_core = CoralAdapter(**alignment).fit(source.core,target_core).transform_source(source.core)
            aligned_mean = mean_norm.inverse_transform(aligned_z).astype(source.mean.dtype)
        initial = decisions(source,aligned_mean,aligned_core,target_mean,target_core,empty,empty,np.zeros(0))
        coordinates = {"flat":{"aligned_real":aligned_z, "source_fitted":{"real_weights":source.weights}},
                       "core":{"aligned_real":aligned_core}}
        graph = feature_graph(coordinates,{"flat":zt,"core":target_core},TEACHER_ALPHA)
        for stage, config in STAGE.items():
            key = f"{name}__{stage}"
            main, aux, final = initial
            log = []
            for iteration in range(1, config["iterations"]+1):
                soft = soft_scores((1.-TEACHER_ALPHA)*main+TEACHER_ALPHA*aux)
                refined = refine_soft_labels(graph,source.y,soft,config["graph_mixing"])
                fraction = config["fraction"]*iteration/config["iterations"]
                keep, pseudo, quality = select_joint_pseudo(main,aux,refined,fraction)
                assert np.all(main[keep].argmax(1)==pseudo) and np.all(aux[keep].argmax(1)==pseudo)
                mass = np.asarray([config["pseudo_weight"]*q*q*source.weights[source.y==c].mean()
                                   for c,q in zip(pseudo,quality)])
                mass *= min(1., .5*source.weights.sum()/max(mass.sum(),1e-12))
                event = dict(iteration=iteration, indices=perm[keep].tolist(), pseudo=pseudo.tolist(),
                             class_counts=np.bincount(pseudo,minlength=3).tolist(),
                             pseudo_mass=float(mass.sum()), source_mass=float(source.weights.sum()))
                log.append(event)
                if not len(keep):
                    break
                shift_inputs = source.y,source.weights
                mshift = bounded_conditional_shift(aligned_z,*shift_inputs,zt,keep,pseudo,quality,config["conditional_strength"])
                cshift = bounded_conditional_shift(aligned_core,*shift_inputs,target_core,keep,pseudo,quality,
                                                   config["conditional_strength"])
                real_mean = mean_norm.inverse_transform(aligned_z+mshift[source.y]).astype(source.mean.dtype)
                real_core = aligned_core+cshift[source.y]
                event.update(mean_shift=np.linalg.norm(mshift,axis=1).tolist(),core_shift=np.linalg.norm(cshift,axis=1).tolist())
                if config["pseudo_weight"] > 0:
                    main,aux,final = decisions(source,real_mean,real_core,target_mean,target_core,keep,pseudo,mass)
                else:
                    main,aux,final = decisions(source,real_mean,real_core,target_mean,target_core,empty,empty,np.zeros(0))
            outcomes[key] = np.stack([final,main.argmax(1),aux.argmax(1)])[:,restore].astype(np.int8)
            traces[key] = log
    assert list(outcomes) == CANDIDATES
    return outcomes, traces
