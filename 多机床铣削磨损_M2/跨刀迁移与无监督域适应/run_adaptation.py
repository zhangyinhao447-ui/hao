"""Lock source-to-source model selection, then fit the anonymous held-tool adaptation pools."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import m2_adaptation as method
from m2_adaptation import HERE, M2, ALIGN, STAGE, CANDIDATES, IDENTITY, exp, previous
from refined_transfer_common import block_score

KEYS = tuple(product(previous.TOOLS,previous.SHOTS,previous.DRAWS))
PARENT = M2/"Tucker真实样本对照"


def tag(key):
    return "T{}_k{}_s{}".format(*key)


def dump(path, obj):
    with NamedTemporaryFile(mode="w",encoding="utf-8",suffix=".partial",dir=path.parent,delete=False) as tmp:
        json.dump(obj,tmp,ensure_ascii=False,indent=2,allow_nan=False)
    Path(tmp.name).replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def work_inputs(key):
    data, manifest, _ = exp.data_io.load(2)
    held,shots,draw = key
    tr,ev,_ = exp.split(data,manifest,shots,draw,held)
    with np.load(PARENT/"folds"/(tag(key)+".npz"),allow_pickle=False) as z:
        np.testing.assert_array_equal(tr,z["tr"])
        np.testing.assert_array_equal(ev,z["ev"])
        spec = json.loads(z["selection"].item())
    assert set(spec["config"]["sources"]) == set(data.meta.tool.to_numpy()[tr]) == set(previous.TOOLS)-{held}
    assert len(tr)==6*shots and len(ev)==928
    return data,tr,ev,spec


def features(data,tr,ev,spec):
    return method.represent(data.meta.iloc[tr],data.m[tr],data.tensor[tr],data.q[tr],data.m[ev],data.tensor[ev],spec)


def select_job(task):
    key,signature = task
    path = HERE/"source_folds"/(tag(key)+".json")
    if path.exists() and previous.read_json(path)["signature"]==signature:
        return tag(key)
    data,tr,_,spec = work_inputs(key)
    source = data.meta.iloc[tr].reset_index(drop=True)
    donors = sorted(map(int,source.tool.unique()))
    predicted = {c:np.full(len(tr),-1,dtype=int) for c in CANDIDATES}
    with threadpool_limits(limits=1):
        for fitting in donors:
            inside = source.tool.to_numpy()==fitting
            view = features(data,tr[inside],tr[~inside],spec)
            outcomes,_ = method.adapt(*view)
            for c,values in outcomes.items():
                predicted[c][~inside] = values[0]
    val_meta = source[["tool","run","stage_code"]].rename(columns={"tool":"rpm","run":"record","stage_code":"label"})
    rows = []
    for i,c in enumerate(CANDIDATES):
        assert np.all(predicted[c]>=0)
        f1 = block_score(np.eye(3)[predicted[c]],np.arange(len(tr)),val_meta,donors)
        rows.append(dict(candidate=c,order=i,**f1))
    selected = max(rows,key=lambda r:(r["robust_selection_score"],r["source_mean_f1"],-r["order"]))["candidate"]
    dump(path,dict(signature=signature,key=list(key),selected=selected,source_scores=rows,source_rows=tr.tolist()))
    return tag(key)


def fit_job(task):
    key,signature,lock_hash = task
    path = HERE/"folds"/(tag(key)+".npz")
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if z["signature"].item()==signature and z["lock_hash"].item()==lock_hash:
                assert z["pred"].shape==(len(CANDIDATES),3,928)
                return tag(key)
    lock = previous.read_json(HERE/"源刀选择锁定.json")
    assert digest(lock)==lock_hash and lock["protocol"]==signature
    selected = lock["choices"][tag(key)]["selected"]
    data,tr,ev,spec = work_inputs(key)
    with threadpool_limits(limits=1):
        source,xm,xc = features(data,tr,ev,spec)
        outcomes,trace = method.adapt(source,xm,xc)
        if key==KEYS[0]:
            shuffle = np.random.default_rng(2026).permutation(len(ev))
            reverse = np.argsort(shuffle)
            test,events = method.adapt(source,xm[shuffle],xc[shuffle])
            for c in CANDIDATES:
                np.testing.assert_array_equal(outcomes[c],test[c][:,reverse])
                assert len(trace[c])==len(events[c])
                for first,second in zip(trace[c],events[c]):
                    np.testing.assert_array_equal(first["indices"],shuffle[second["indices"]])
                    np.testing.assert_array_equal(first["pseudo"],second["pseudo"])
                    np.testing.assert_allclose(first["pseudo_mass"],second["pseudo_mass"],rtol=1e-12)
    # Check a complete transfer-without-adaptation replay after all predictions are committed in memory.
    with np.load(PARENT/"folds"/path.name,allow_pickle=False) as original:
        for i,label in enumerate(("means_tucker","means","tucker_only")):
            np.testing.assert_array_equal(outcomes[IDENTITY][i],original["pred"][original["arms"].tolist().index(label)])
    with NamedTemporaryFile(dir=path.parent,suffix=".partial",delete=False) as tmp:
        np.savez_compressed(tmp,signature=signature,lock_hash=lock_hash,selected=selected,tr=tr,ev=ev,
                            arms=np.asarray(CANDIDATES),heads=np.array(["fused","means","tucker"]),
                            pred=np.stack([outcomes[c] for c in CANDIDATES]),trace=json.dumps(trace))
    Path(tmp.name).replace(path)
    return tag(key)


def protocol():
    exp.data_io.prepare(2)
    assert previous.read_json(PARENT/"protocol.json")["tools"] == list(previous.TOOLS)
    modules = (method,method.mean_readout,exp.state,exp.sparse,exp.gate,exp.dg)
    ancestors = [Path(__file__),*(Path(m.__file__) for m in modules)]
    d1 = method.ROOT/"跨工况基线_Data1"
    ancestors += [d1/(f+".py") for f in ("adaptation_matched_study","feature_adaptation","class_preserving_adaptation",
                                          "svm_score_tools","refined_transfer_common","packet_transfer_common")]
    return dict(tools=previous.TOOLS,shots=previous.SHOTS,draws=previous.DRAWS,labels=["early","middle","late"],
                labeled_training="Same two source tools, same sampled six tool/stage cells, 6*k labeled real files.",
                primary="source_selected",candidates=CANDIDATES,alignments=ALIGN,stages=STAGE,
                transfer="Fit the previously source-selected M2 Tucker representation, source SVMs and the frozen "
                         "M2 directional readout using the two source tools. No external-machine weights or records.",
                target_access="Outer UDA uses all 928 anonymous paired mean/core features of the held tool. "
                              "That same batch is subsequently scored. No target stage, VB, time, processing "
                              "conditions, file name or target prior is passed to adaptation. No time smoothing.",
                method="Original Data1 3x3 alignment/stage functions. Align source-standardized per-axis means "
                       "and metric-scaled Tucker cores. Return adapted means to Newtons before the physical readout. "
                       "Preserve the M2 classifier and directional gate; refit with transformed source and, in "
                       "pseudo arms only, confidence-weighted labeled-by-model target examples. Only real labeled "
                       "sources vote as neighbors. Freeze original M2 per-fold rank, C, gamma and gate choices.",
                graph_teacher_weight=method.TEACHER_ALPHA,graph_neighbors=15,graph_iterations=20,
                pseudo_mass_cap_fraction=.5,uses_gan=False,
                selection="Use the other sampled source tool as an anonymous target in each direction. "
                          "After fitting, assess using its budgeted labels. Use Data1 block_score: 0.8 times "
                          "(0.7 * mean directional macro-F1 + 0.3 * worst directional macro-F1) + 0.2 * "
                          "worst within-source-stage time-quarter macro-F1. Ties prefer mean F1 then grid order. "
                          "Lock all 27 choices before fitting outer UDA. Identity is eligible.",
                tie_order="Sort the paired anonymous feature rows by their numerical bytes' SHA256 before Data1 "
                          "graph and pseudo selection so reproducible ties do not use machining chronology.",
                inputs=dict(parent_protocol=previous.fingerprint(PARENT/"protocol.json"),
                            features=previous.fingerprint(previous.REFERENCE/"features.json"),
                            parent_folds={tag(k):previous.fingerprint(PARENT/"folds"/(tag(k)+".npz")) for k in KEYS}),
                implementation={p.name:previous.fingerprint(p) for p in ancestors})


def run(workers):
    doc = protocol()
    signature = digest(doc)
    for name in ("source_folds","folds"):
        (HERE/name).mkdir(exist_ok=True)
    dump(HERE/"protocol.json",{**doc,"signature":signature})
    with ProcessPoolExecutor(max_workers=workers,initializer=exp.state_run.prior.setup) as pool:
        tasks = [pool.submit(select_job,(key,signature)) for key in KEYS]
        for i,j in enumerate(as_completed(tasks),1):
            print(f"Source selection {i}/27 {j.result()}",flush=True)
        choices = {}
        for key in KEYS:
            f = HERE/"source_folds"/(tag(key)+".json")
            a = previous.read_json(f)
            assert a["signature"]==signature and tuple(a["key"])==key
            choices[tag(key)] = dict(selected=a["selected"],sha256=previous.fingerprint(f))
        lock = dict(protocol=signature,choices=choices)
        dump(HERE/"源刀选择锁定.json",lock)
        lock_hash = digest(lock)
        tasks = [pool.submit(fit_job,(key,signature,lock_hash)) for key in KEYS]
        for i,j in enumerate(as_completed(tasks),1):
            print(f"Anonymous target fit {i}/27 {j.result()}",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=3)
    run(ap.parse_args().workers)
