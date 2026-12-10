"""Replicate M1's frozen directional fusion rule on the three M2 tools."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import prepare_m2 as data
import run_m1_direction_checked_fusion as rule
from run_m1_direction_checked_fusion import base, own, previous, prior, read_json

OUT = data.ROOT / "direction_checked_fusion_v1"
GRID = list(base.configurations())


def freeze_protocol():
    reference = read_json(rule.OUT / "protocol.json")
    assert base.digest(rule.OUT / "protocol.json") == read_json(rule.OUT / "lock.json")["protocol.json"]
    assert base.digest(Path(rule.__file__)) == reference["code"]
    assert reference["core_weights"] == list(previous.WEIGHTS) and reference["f1_tolerance"] == rule.TOL
    m1_code = read_json(own.PREVIOUS / "protocol.json")["sha256"]
    paths = [Path(data.prep.__file__), Path(base.__file__), Path(data.curve.__file__),
             *(base.PRIOR / name for name in ["soft_balanced_tucker.py", "tucker_core.py", "improve_svm.py"])]
    assert all(m1_code[p.name] == base.digest(p) for p in paths)
    protocol = dict(
        population="Only M2/T4,T5,T6: one 4096-point stable force slice per usable run; leave out entire tools.",
        labeling="Fit two knots in that tool's wear vs cumulative cutting-contact time, using the same M1 "
                 "fit and VB intervals. The model only sees force features; target stages only score predictions.",
        branches="Main: three signed force means and RBF-SVM. Auxiliary: balanced Tucker core and RBF-SVM.",
        branch_selection="Reproduce the M1 candidate grid and source-only parameter selection on M2: "
                         "select the main on the three means; inherit core parameters from the source-selected "
                         "full/core configuration as in M1. Full cepstrum is not a final voting branch. "
                         "Rank by mean source macro-F1, worst source macro-F1, then original grid order.",
        grid=GRID, core_weights=reference["core_weights"], eligibility=reference["eligibility"],
        tiebreak=reference["selection"], f1_tolerance=reference["f1_tolerance"],
        evaluation="Fit each final branch on the two M2 sources and apply both to each slice of the held tool. "
                   "Reuse the identical main scores for the baseline. Equal-weight mean of the three tools. "
                   "No GAN, smoothing, domain adaptation, M1 training examples or M1 fitted parameters.",
        frozen_m1_rule=base.digest(rule.OUT / "protocol.json"), data=base.digest(data.OUT / "prepared.json"),
        scripts={p.name: base.digest(p) for p in [Path(__file__), Path(data.__file__), Path(previous.__file__),
                                                  Path(own.__file__), Path(prior.__file__)]})
    protocol = json.loads(json.dumps(protocol))
    path = OUT / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Existing M2 results use a different protocol.")
    base.write_json(path, protocol)


def load_inputs():
    meta = pd.read_csv(data.OUT / "per_tool_wear_stage_labels.csv", usecols=[
        "signal_row", "file", "machine", "tool", "run", "stage_code"])
    meta = meta.dropna(subset=["signal_row"]).sort_values("signal_row").reset_index(drop=True)
    meta["signal_row"] = meta.signal_row.astype(int)
    means, tensor = [np.load(data.OUT / name) for name in ("force_means.npy", "cepstrum.npy")]
    assert means.shape == (len(meta), 3) and tensor.shape == (len(meta), 3, 65, 8)
    assert meta.machine.eq(2).all() and set(meta.tool) == set(data.TOOLS)
    assert meta.file.is_unique and not meta.duplicated(["tool", "run"]).any()
    np.testing.assert_array_equal(meta.signal_row, np.arange(len(meta)))
    return meta, means, tensor


def select_parameters(meta, means, tensor, held, sources, audit):
    tools, labels = meta.tool.to_numpy(), meta.stage_code.to_numpy()
    evaluations = []
    for donor, valid in (sources, sources[::-1]):
        train, test = np.flatnonzero(tools == donor), np.flatnonzero(tools == valid)
        scores = own.predict(means, tensor, tools, labels, train, test, GRID)
        f1 = [base.macro(labels[test], s.argmax(1)) for s in scores]
        evaluations.append(f1)
        audit.extend(dict(held=held, donor=donor, valid=valid, candidate=i, macro_f1=v)
                     for i, v in enumerate(f1))
    avg, worst = np.mean(evaluations, axis=0), np.min(evaluations, axis=0)
    winners = {}
    for name in ["statistics", "fusion"]:
        group = [i for i, cfg in enumerate(GRID) if cfg[0] == name]
        winners[name] = max(group, key=lambda i: (avg[i], worst[i], -i))
    main, auxiliary = GRID[winners["statistics"]], GRID[winners["fusion"]]
    return dict(sources=sources, mean_candidate=prior.STATS_GRID.index(main), mean_config=main,
                base_configs=[auxiliary])


def select(meta, means, tensor):
    param_rows, weight_rows, selected = [], [], {}
    for held in data.TOOLS:
        sources = [k for k in data.TOOLS if k != held]
        print(f"Source selection for T{held}: {sources}", flush=True)
        fold = select_parameters(meta, means, tensor, held, sources, param_rows)
        directions = []
        for donor, valid in (sources, sources[::-1]):
            idx, main, core = previous.branch_scores(meta, means, tensor, [donor], valid, fold)
            y = meta.stage_code.iloc[idx].to_numpy()
            main_pred = main.argmax(1)
            correct_main = int((main_pred == y).sum())
            f1_main = base.macro(y, main_pred)
            for w in previous.WEIGHTS:
                pred = previous.combine(main, core, w).argmax(1)
                correct, f1 = int((pred == y).sum()), base.macro(y, pred)
                directions.append(dict(held=held, donor=donor, valid=valid, core_weight=w, n=len(y),
                                       main_correct=correct_main, correct=correct, main_macro_f1=f1_main,
                                       macro_f1=f1, direction_ok=bool(correct >= correct_main and
                                                                     f1 + rule.TOL >= f1_main)))
        weight_rows.extend(directions)
        grouped = pd.DataFrame(directions).groupby("core_weight")
        assert grouped.size().eq(2).all()
        allowed, avg, worst = grouped.direction_ok.all(), grouped.macro_f1.mean(), grouped.macro_f1.min()
        assert allowed.at[0.]
        weight = max(allowed.index[allowed], key=lambda w: (avg.at[w], worst.at[w], -w))
        selected[str(held)] = dict(**fold, weight=float(weight), eligible_weights=allowed.index[allowed].tolist(),
                                   source_macro_f1=avg.at[weight])
    pd.DataFrame(param_rows).to_csv(OUT / "parameter_validation.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(OUT / "source_validation.csv", index=False)
    base.write_json(OUT / "selected.json", selected)
    files = ["protocol.json", "parameter_validation.csv", "source_validation.csv", "selected.json"]
    base.write_json(OUT / "lock.json", {name: base.digest(OUT / name) for name in files})


def evaluate(meta, means, tensor):
    assert all(base.digest(OUT / n) == h for n, h in read_json(OUT / "lock.json").items())
    selected = read_json(OUT / "selected.json")
    frames, rows = [], []
    for held in data.TOOLS:
        fold = selected[str(held)]
        assert held not in fold["sources"] and set(fold["sources"]) | {held} == set(data.TOOLS)
        idx, main, core = previous.branch_scores(meta, means, tensor, fold["sources"], held, fold)
        fused = previous.combine(main, core, fold["weight"])
        frame = meta.iloc[idx][["signal_row", "file", "machine", "tool", "run", "stage_code"]].copy()
        for name, score in [("main", main), ("core", core), ("fusion", fused)]:
            frame[name + "_pred"] = score.argmax(1)
            frame[[name + "_" + s for s in prior.SCORE_COLS]] = score
        frames.append(frame)
        row = dict(tool=held, n=len(idx), core_weight=fold["weight"])
        for name in ["main", "fusion"]:
            pred = frame[name + "_pred"]
            right = frame.stage_code.eq(pred)
            row[name + "_correct"] = int(right.sum())
            row[name + "_accuracy"] = right.mean()
            row[name + "_macro_f1"] = base.macro(frame.stage_code, pred)
        for metric in ["accuracy", "macro_f1"]:
            row["delta_" + metric + "_pp"] = 100 * (row["fusion_" + metric] - row["main_" + metric])
        main_ok, fusion_ok = frame.main_pred.eq(frame.stage_code), frame.fusion_pred.eq(frame.stage_code)
        row["corrected"], row["added_errors"] = int((~main_ok & fusion_ok).sum()), int((main_ok & ~fusion_ok).sum())
        rows.append(row)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "comparison.csv", index=False)
    means = results.filter(regex="_(accuracy|macro_f1|pp)$").mean()
    means.to_frame().T.to_csv(OUT / "three_tool_means.csv", index=False)
    print(results.to_string(index=False), flush=True)
    print(means.to_string(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=3):
        data.prepare()
        freeze_protocol()
        inputs = load_inputs()
        select(*inputs)
        evaluate(*inputs)
