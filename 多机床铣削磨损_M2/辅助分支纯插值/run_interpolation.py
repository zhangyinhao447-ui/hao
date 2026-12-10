"""Paired M2 interpolation experiment on the source-only and class-adjusted Tucker readouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "跨刀迁移与无监督域适应"
sys.path.insert(0, str(PARENT))
import run_adaptation as prior
from run_adaptation import method as uda, exp
import sequential_m3 as interpolation

ARMS = ("direct_real", "direct_interp", "adapt_real", "adapt_repeat", "adapt_interp", "adapt_interp_feedback")
HEADS = ("fused", "means", "tucker")
REFERENCE = {"direct_real": "identity__none", "adapt_real": "identity__conditional"}
EMPTY = np.empty(0, dtype=int)


def project(data, tr, ev, spec):
    """The projector receives labeled source rows and anonymous target force/tensor arrays."""
    n = len(tr)
    rows = np.r_[tr, ev]
    local = SimpleNamespace(meta=data.meta.iloc[tr][["stage_code", "tool", "run"]].reset_index(drop=True),
                            q=data.q[tr], m=data.m[rows], tensor=data.tensor[rows])
    tensor = exp.state.StateTensors(local, np.arange(n), np.arange(n, len(rows)), spec["config"])
    choice = spec["choices"]["choices"]["state"]
    view = tensor.readouts(choice["energy"], [choice["power"]])[choice["power"]]
    fit = SimpleNamespace(**{key: getattr(view, key) for key in ("x", "y", "w", "tool", "run", "q", "mean_key", "aux_key")})
    power, decoder = choice["aux"]
    gain = exp.sparse.aux_scale(fit.x[:, 3:], fit.y, fit.tool, power)
    source = uda.Source(local.m[:n], fit.x[:, 3:] * gain, fit.y, fit.tool, fit.run, fit.w,
                        spec["choices"]["main"], fit.aux_key, decoder, exp.direction.decode(spec["gate_tucker"]["routes"]))
    return fit, gain, source, local.m[n:], view.v[:, 3:] * gain


def source_bank(fit, gain, key, tr):
    held, shots, draw = key
    assert held not in fit.tool and len(fit.y) == 6 * shots
    plan, background = exp.state_run.model.background_plan(fit)
    quality = exp.state_run.qa.Quality(plan)
    row = dict(held=held, shots=shots, sample_seed=draw)
    ids, selected, _, mass, tiers = interpolation.first_bank(plan, quality, row)
    a, b, ref, lam, y = (selected[k] for k in ("a", "b", "ref", "lam", "y"))
    assert np.all((lam >= .2) & (lam <= .8))
    np.testing.assert_array_equal(fit.y[a], y)
    np.testing.assert_array_equal(fit.y[b], y)
    np.testing.assert_array_equal(fit.y[ref], y)
    assert np.all(fit.tool[a] != fit.tool[b]) and np.all((ref != a) & (ref != b))
    rebuilt = plan.background[ref] + (1-lam[:, None])*plan.residual[a] + lam[:, None]*plan.residual[b]
    np.testing.assert_allclose(rebuilt, selected["anchor"], atol=1e-12)
    for stage in range(3):
        assert (y == stage).sum() <= .25 * (fit.y == stage).sum()
        assert mass[y == stage].sum() <= .10 * fit.w[fit.y == stage].sum() + 1e-8
    np.testing.assert_array_equal(fit.x[ref], selected["real"])
    interp = dict(x=selected["anchor"][:, 3:] * gain, y=y, w=mass)
    repeat = dict(x=selected["real"][:, 3:] * gain, y=y, w=mass)
    audit = dict(slot=ids, a=tr[a], b=tr[b], ref=tr[ref], lam=lam, stage=y, weight=mass, tier=tiers,
                 core=interp["x"], real_weight=fit.w.sum(), background_fraction=background["background_fraction"])
    return interp, repeat, audit


@dataclass
class Geometry:
    main: np.ndarray
    real_core: np.ndarray
    stage_shift: np.ndarray
    votes: np.ndarray


class Batch:
    def __init__(self, source, target_mean, target_core):
        self.source = source
        self.order = uda.anonymous_order(target_mean, target_core)
        self.restore = np.argsort(self.order)
        self.mean, self.core = target_mean[self.order], target_core[self.order]
        self.scale = StandardScaler().fit(source.mean)
        self.zm = self.scale.transform(source.mean.astype(np.float64))
        self.zt = self.scale.transform(self.mean.astype(np.float64))
        coords = {"flat": {"aligned_real": self.zm, "source_fitted": {"real_weights": source.weights}},
                  "core": {"aligned_real": source.core}}
        self.graph = uda.feature_graph(coords, {"flat": self.zt, "core": self.core}, uda.TEACHER_ALPHA)

    def geometry(self, real_mean, shift):
        source = self.source
        main = uda.mean_scores(source, real_mean, self.mean, EMPTY, EMPTY, np.empty(0))
        real_core = source.core + shift[source.y]
        fit = SimpleNamespace(x=np.column_stack([real_mean, real_core]), y=source.y, tool=source.tool)
        neighbors = exp.gate.RealCoreSupport(fit, (0., source.decoder))
        return Geometry(main, real_core, shift, exp.dg.donor_votes(neighbors, self.core))

    def readout(self, geom, extra=None):
        source = self.source
        training = None
        if extra is not None and len(extra["y"]):
            training = {**extra, "x": extra["x"] + geom.stage_shift[extra["y"]]}
        model = uda.mean_readout.CoreSVM(geom.real_core, source.y, source.weights, *source.kernel, fake=training)
        aux = np.tanh(exp.sparse.decode(exp.sparse.pairwise(model, self.core), source.decoder))
        fused, admitted, _ = exp.dg.Evidence(geom.main, aux, geom.votes).predict(source.rules)
        pred = np.stack([fused, geom.main.argmax(1), aux.argmax(1)])[:, self.restore].astype(np.int8)
        return SimpleNamespace(aux=aux, pred=pred, admitted=admitted[self.restore])

    def adjust(self, geom, decision, extra):
        """Run both iterations of the original fixed within-stage adjustment with this teacher."""
        source = self.source
        cfg = uda.STAGE["conditional"]
        trace = []
        for step in range(1, cfg["iterations"] + 1):
            soft = uda.soft_scores((1-uda.TEACHER_ALPHA)*geom.main + uda.TEACHER_ALPHA*decision.aux)
            refined = uda.refine_soft_labels(self.graph, source.y, soft, cfg["graph_mixing"])
            fraction = cfg["fraction"] * step / cfg["iterations"]
            keep, pseudo, confidence = uda.select_joint_pseudo(geom.main, decision.aux, refined, fraction)
            trace.append(dict(indices=self.order[keep].tolist(), pseudo=pseudo.tolist()))
            if not len(keep):
                break
            args = keep, pseudo, confidence, cfg["conditional_strength"]
            ms = uda.bounded_conditional_shift(self.zm, source.y, source.weights, self.zt, *args)
            cs = uda.bounded_conditional_shift(source.core, source.y, source.weights, self.core, *args)
            moved = self.scale.inverse_transform(self.zm + ms[source.y]).astype(source.mean.dtype)
            geom = self.geometry(moved, cs)
            decision = self.readout(geom, extra)
        return geom, decision, trace

    def compare(self, interp, repeat):
        start = self.geometry(self.source.mean, np.zeros((3, self.core.shape[1])))
        real, augmented = self.readout(start), self.readout(start, interp)
        fixed, adapted, teacher = self.adjust(start, real, None)
        _, feedback, teacher_interp = self.adjust(start, augmented, interp)
        repeated, isolated = self.readout(fixed, repeat), self.readout(fixed, interp)
        arms = dict(zip(ARMS, (real, augmented, adapted, repeated, isolated, feedback)))
        for before, after in ((real, augmented), (adapted, repeated), (adapted, isolated)):
            np.testing.assert_array_equal(before.pred[1], after.pred[1])
        return arms, {"real": teacher, "feedback": teacher_interp}


def fit_one(task):
    key, signature = task
    name = prior.tag(key)
    path = HERE / "folds" / (name + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if z["signature"].item() == signature and z["pred"].shape == (len(ARMS), 3, 928):
                return name
    data, tr, ev, spec = prior.work_inputs(key)
    with threadpool_limits(limits=1):
        fit, gain, source, mean, core = project(data, tr, ev, spec)
        interp, repeat, audit = source_bank(fit, gain, key, tr)
        arms, traces = Batch(source, mean, core).compare(interp, repeat)
        if key == prior.KEYS[0]:
            perm = np.random.default_rng(2026).permutation(len(ev))
            check, logs = Batch(source, mean[perm], core[perm]).compare(interp, repeat)
            reverse = np.argsort(perm)
            for arm in ARMS:
                np.testing.assert_array_equal(arms[arm].pred, check[arm].pred[:, reverse])
                np.testing.assert_array_equal(arms[arm].admitted, check[arm].admitted[reverse])
            for teacher, events in traces.items():
                assert len(events) == len(logs[teacher])
                for orig, shuffled in zip(events, logs[teacher]):
                    np.testing.assert_array_equal(orig["indices"], perm[shuffled["indices"]])
                    np.testing.assert_array_equal(orig["pseudo"], shuffled["pseudo"])
    with np.load(PARENT / "folds" / path.name, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["tr"], tr)
        np.testing.assert_array_equal(z["ev"], ev)
        for label, control in REFERENCE.items():
            np.testing.assert_array_equal(arms[label].pred, z["pred"][z["arms"].tolist().index(control)])
        locked = json.loads(z["trace"].item())[REFERENCE["adapt_real"]]
        assert len(locked) == len(traces["real"])
        for prev, now in zip(locked, traces["real"]):
            for field in ("indices", "pseudo"):
                np.testing.assert_array_equal(prev[field], now[field])
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        np.savez_compressed(tmp, signature=signature, tr=tr, ev=ev, arms=ARMS, heads=HEADS,
                            pred=np.stack([v.pred for v in arms.values()]),
                            admitted=np.stack([v.admitted for v in arms.values()]),
                            traces=json.dumps(traces), **audit)
    Path(tmp.name).replace(path)
    return name


def run(workers):
    exp.data_io.prepare(2)
    fingerprint = prior.previous.fingerprint
    modules = (uda, prior, exp.state, exp.sparse, exp.dg, exp.gate, exp.state_run, exp.state_run.model,
               exp.state_run.model.original, exp.state_run.qa, exp.data_io.features, interpolation)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    doc = dict(tools=prior.previous.TOOLS, shots=prior.previous.SHOTS, draws=prior.previous.DRAWS, arms=ARMS, heads=HEADS,
               primary=["adapt_real", "adapt_interp"], secondary=["direct_interp", "adapt_repeat", "adapt_interp_feedback"],
               sampling="M2: two labeled source tools, k per source and stage; held tool contributes 928 anonymous test features.",
               interpolation="Original cross-tool, same-stage matched source pair sampler, source-estimated process background, "
                             "lambda uniform in [0.2,0.8], independent source-only interpolation admission and weighting. "
                             "Each stage has a maximum of 25% extra rows and 10% extra loss mass. No GAN or GAN-paired screening.",
               placement="Use interpolated metric-scaled Tucker cores only in the auxiliary SVM after fitting the real-only "
                         "projection. The fixed comparison reuses the two real-only UDA iterations, mean scores, class shifts "
                         "and real neighbor votes. Apply the same per-stage core shift to additional samples.",
               controls="Direct transfer uses the same source bank. Matched repeat substitutes the measured source reference "
                        "for each interpolated vector, retaining label and mass. Feedback fits the augmented auxiliary SVM "
                        "before each of the same two UDA iterations and allows it to influence target-stage assignments.",
               selection="Same frozen source-selected M2 rank, feature scales, SVM parameters and directional gate in every arm. "
                         "Adapted arms use fixed identity__conditional from the previous experiment. Fit all folds before scoring.",
               content={p.name: fingerprint(p) for p in files},
               inputs=dict(parent_protocol=fingerprint(PARENT / "protocol.json"),
                           features=fingerprint(prior.previous.REFERENCE / "features.json"),
                           baseline={prior.tag(k): fingerprint(PARENT / "folds" / (prior.tag(k) + ".npz")) for k in prior.KEYS}))
    signature = prior.digest(doc)
    (HERE / "folds").mkdir(exist_ok=True)
    prior.dump(HERE / "protocol.json", {**doc, "signature": signature})
    with ProcessPoolExecutor(max_workers=workers, initializer=exp.state_run.prior.setup) as pool:
        futures = [pool.submit(fit_one, (key, signature)) for key in prior.KEYS]
        for i, job in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(futures)} {job.result()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
