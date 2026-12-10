"""Run A--E before synthetic experiments. All target truth is confined to offline scoring."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import torch

import shared_transfer as exp
from shared_transfer import OUT, old


def choose_weight(meta, mu, tensors, sources, keys, rank):
    rows = []
    for donor, validation in (sources, sources[::-1]):
        tr = np.flatnonzero(meta.tool == donor)
        ev = np.flatnonzero(meta.tool == validation)
        y, ds = meta.stage_code.to_numpy()[tr], meta.tool.to_numpy()[tr]
        f = exp.tensors_for_fold(mu, tensors, tr, ev, y, ds, rank)
        x, v, _, _, _ = exp.fit_shared(f, y, ds, keys, conditional=False)
        scores = exp.readout(x, v, y, keys)
        # Inner validation labels are from the two source tools, used only after predicting.
        for w in exp.GRID_W:
            pred = exp.fuse(scores, w).argmax(1)
            rows.append(dict(donor=int(donor), validation=int(validation), w=float(w),
                             macro_f1=f1_score(meta.stage_code.iloc[ev], pred, average="macro")))
    grouped = pd.DataFrame(rows).groupby("w").macro_f1
    w = max(exp.GRID_W, key=lambda a: (grouped.mean()[a], grouped.min()[a], -a))
    return float(w), rows


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    meta, mu, tensors = exp.data()
    inputs = [old.PACKED / "force_means.npy", old.PACKED / "per_tool_wear_stage_labels.csv",
              old.FLUCTUATION, old.HERE / "process_conditions.npy", old.archive.OUT / "selected.json",
              old.PACKED / "turnpoints.json", Path(exp.__file__), Path(__file__),
              Path(old.__file__), Path(old.base.__file__), old.WORK / "跨工况基线_Data1" / "class_preserving_adaptation.py"]
    protocol = dict(
        folds=[4, 5, 6], seeds=[42, 2026, 3407], order="A,B,C,D,E across all folds; then F across all folds; G; H",
        source="All 1856 labelled files; natural unit SVM weights. Tucker source tool x stage cells equal.",
        target="928 anonymous real feature vectors/tensors. Target truth, VB, time, process conditions and file order excluded from fitting.",
        tuning="Archived source-selected RBF keys and Tucker ranks. One new common w for B--H from bidirectional inner D scores, max mean Macro-F1, then worst direction, then smallest w. 0:.05:.5.",
        transfer=dict(initial="source balanced HOOI, four iterations", maps="orthogonal Cayley, three modes", basis="orthonormal QR",
                      iterations=72, round_size=24, lr=.002, recon=1, discriminate=.15, identity=.05, stage=.15,
                      pseudo="agreement of two SVMs and k15 graph, 20 propagation steps. Per-class top 25% then 50%; at least three supported rows per used class."),
        generation=dict(wear="separate NNLS local quadratic b,c>=0 fit to all released late VB for each donor; t in minutes",
                        endpoint="within same late source tool, <=40 runs, standardized condition distance <=1.5, >=5 um fitted VB span; an internal real conditioning reference required",
                        total="ceil(real late count / 2) per fold, allocated proportionally to donors; no early/middle synthesis",
                        time="uniform fraction [0.2,0.8], deterministic endpoint plan fixed for every arm/seed",
                        gan="one model per source tool, 180 generator updates, 2 critic updates each, 32 real late source references per batch, 8 noise dimensions; two critics WGAN-GP=10",
                        single="parallel core head uses matched 3D context from seed mean and first 3 noise entries, no generated mean; equal trainable size and initial tensors",
                        monotone="frozen real-source-only per-tool standardized ridge wear estimator. Comparable-process pairs; normalized wear target margin 0.5*delta; coefficient 0.5 in H and zero in G",
                        report="hold out real-file generalization; generation-order checks on identical comparable generated pairs"),
        sha256={str(i.relative_to(old.WORK)):old.base.digest(i) for i in inputs})
    old.write_json(OUT / "protocol.json", protocol)
    baseline_signature = old.base.digest(OUT / "protocol.json")
    for held in (4, 5, 6):
        prefix = OUT / f"baseline_T{held}.npz"
        info_path = OUT / f"baseline_T{held}.json"
        if prefix.exists() and info_path.exists():
            prev = json.loads(info_path.read_text(encoding="utf-8"))
            if prev["protocol"] == baseline_signature and prev["sha256"] == old.base.digest(prefix):
                print(f"A-E T{held} verified", flush=True)
                continue
        spec, keys, rank = exp.params(held)
        sources = spec["sources"]
        print(f"A-E T{held}: inner source-tool calibration", flush=True)
        w, inner = choose_weight(meta, mu, tensors, sources, keys, rank)
        tr = np.flatnonzero(meta.tool != held)
        ev = np.flatnonzero(meta.tool == held)
        assert len(tr) == 1856 and len(ev) == 928 and not np.intersect1d(tr, ev).size
        y, domain = meta.stage_code.to_numpy()[tr], meta.tool.to_numpy()[tr]
        assert set(sources) == set(domain)
        f = exp.tensors_for_fold(mu, tensors, tr, ev, y, domain, rank)
        xb, vb = f.baseline
        sb = exp.readout(xb, vb, y, keys)
        shift, old_trace = old.adapt_real_only(xb, vb, y, np.ones(len(y)), keys, sb)
        sc = exp.readout(xb + shift[y], vb, y, keys)
        # Check the raw (pre-fusion) scores against the previous full natural-weight experiment.
        with np.load(old.OUT / f"T{held}_wear66.npz") as archive:
            for scores, label in ((sb, "source"), (sc, "uda")):
                np.testing.assert_allclose(scores, archive[f"s_natural_{label}_real_0"], atol=2e-6, rtol=2e-6)
        arrays = dict(tr=tr, te=ev, source_y=y, w=w, scores_A=sb[:1], scores_B=sb, scores_C=sc)
        logs = {}
        for arm, conditional in (("D", False), ("E", True)):
            print(f"A-E T{held}: {arm} shared tensor fit", flush=True)
            x, v, state, history, trace = exp.fit_shared(f, y, domain, keys, conditional)
            scores = exp.readout(x, v, y, keys)
            arrays[f"scores_{arm}"] = scores
            logs[arm] = dict(objectives=history, pseudo=trace)
            if conditional:
                arrays.update(source_x=x, target_x=v, **state)
                for idx, saved, is_source in ((tr, x, True), (ev, v, False)):
                    regenerated = exp.encode_raw(tensors[idx], mu[idx], state, is_source)
                    np.testing.assert_allclose(regenerated,saved,atol=1e-4,rtol=2e-5)
        for arm in "ABCDE":
            s = arrays["scores_"+arm]
            arrays["pred_"+arm] = (s[0] if arm == "A" else exp.fuse(s, w)).argmax(1)
        old.save_arrays(prefix, arrays)
        old.write_json(info_path, dict(protocol=baseline_signature, sha256=old.base.digest(prefix),
                       tool=held, sources=sources, keys=keys, rank=rank, weight=w, inner_validation=inner,
                       archive_reference_weight=spec["weight"], old_trace=old_trace, shared=logs))
        print(f"A-E T{held} complete, w={w:.2f}", flush=True)
    print("A-E complete for all three tools", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
