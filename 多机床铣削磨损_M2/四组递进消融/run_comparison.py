"""M2 four-arm comparison, frozen source-only versus adapted coordinates, identical late augmentation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
sys.path.insert(0, str(M2 / "晚期生成_分类边界修正"))
import boundary
import train as spectral
from pair_readout import metrics, votes
from run_augmentation import fold_banks

local = boundary.local
exp = local.exp
gen = spectral.gen
SEEDS = (42, 2026, 3407)
ARMS = ("mean", "tucker", "generated", "full")
NAMES = dict(mean="仅三均值", tucker="三均值＋源刀 Tucker",
             generated="三均值＋源刀 Tucker＋研究内容一", full="总方案（加入共享张量迁移）")
OUT = HERE / "results"


def decision_pair(scores, side):
    plain = scores.argmax(axis=1)
    return plain, local.combine(plain, side)


def measured_side(scores, votes_per_donor, cfg):
    gap = scores[:, 0] - scores[:, 1]
    return local.reference_side(gap, votes_per_donor, cfg["band"], cfg["quorum"])


def augmented_scores(x, v, y, keys, weight, anchor_fake, updated_core):
    """Use the reference SVM scales, exactly as in the current protected pipeline."""
    yy = boundary.late_y(y, len(anchor_fake))
    mean_head = boundary.MarginSVM(np.vstack((x[:, :3], anchor_fake[:, :3])), yy, keys[0])
    core_head = boundary.MarginSVM(np.vstack((x[:, 3:], updated_core)), yy, keys[1])
    original = boundary.MarginSVM(np.vstack((x[:, 3:], anchor_fake[:, 3:])), yy, keys[1])
    mu_margin = mean_head.raw(v[:, :3]) / mean_head.scale
    merged = boundary.fuse_margins(mu_margin, core_head.raw(v[:, 3:]) / original.scale, weight)
    original_merged = boundary.fuse_margins(mu_margin, original.raw(v[:, 3:]) / original.scale, weight)
    return merged, original_merged


def train_source_generation(x, y, keys, banks, draws, triplets, seed):
    original, proposed, conditions, logs = [], [], [], []
    for bank, draw, data in zip(banks, draws, triplets):
        base, gan_log = gen.generate(bank, draw, seed, serial=True, monotone=0.5)
        candidate, side, _, spectral_log = spectral.fit_head(data, draw, base[:, :3], seed, serial=True)
        np.testing.assert_array_equal(candidate[:, :3], base[:, :3])
        proposal = boundary.wear_projection(base[:, 3:], candidate[:, 3:], draw["wear_x"][:, 3:],
                                            bank.glimit[3:], bank.rcoef[3:])
        original.append(base)
        proposed.append(proposal)
        conditions.append(side)
        logs.append(dict(donor=bank.tool, n=len(base), gan=gan_log, paired_spectral=spectral_log))
    original = np.vstack(original)
    yy = boundary.late_y(y, len(original))
    ref = boundary.MarginSVM(np.vstack((x[:, 3:], original[:, 3:])), yy, keys[1])
    protected, steps = boundary.protect(ref, original[:, 3:], np.vstack(proposed), len(y))
    start = 0
    for bank, draw in zip(banks, draws):
        active = slice(start, start + len(draw["donor"]))
        drift = (protected[active] - original[active, 3:]) @ bank.rcoef[3:]
        np.testing.assert_allclose(drift, 0., rtol=0., atol=2e-7)
        start = active.stop
    return original, protected, np.vstack(conditions), steps, logs


def fit_fold(held):
    meta, mu, tensor = exp.data()
    process = np.load(exp.old.HERE / "process_conditions.npy")
    base, _, target_plan = boundary.audit.fold(held)
    tr, te, y = base["tr"], base["te"], base["source_y"]
    dom = meta.tool.to_numpy()[tr]
    np.testing.assert_array_equal(y, meta.stage_code.to_numpy()[tr])
    assert len(tr) == 1856 and len(te) == 928 and set(dom) == {4, 5, 6} - {held}
    assert set(meta.tool.to_numpy()[te]) == {held} and not np.intersect1d(tr, te).size
    _, keys, rank = exp.params(held)
    cfg = boundary.source_lock(held)
    assert cfg["weight"] == float(base["w"]) and set(cfg["sources"]) == set(dom)
    w = cfg["weight"]
    # In arms 1-3 the target array is transformed only by objects fitted on the source rows.
    x, v = exp.tensors_for_fold(mu, tensor, tr, te, y, dom, rank).baseline
    source_scores = exp.readout(x, v, y, keys)
    np.testing.assert_allclose(source_scores, base["scores_B"], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(source_scores[0], base["scores_A"][0], rtol=2e-6, atol=2e-6)
    donor_votes, _ = local.fractions(x, v, y, dom)
    a_scores, b_scores = source_scores[0], exp.fuse(source_scores, w)
    b_side = measured_side(b_scores, donor_votes, cfg)
    a_plain, a_common = decision_pair(a_scores, measured_side(a_scores, donor_votes, cfg))
    b_plain, b_common = decision_pair(b_scores, b_side)
    np.testing.assert_array_equal(a_plain, base["pred_A"])
    np.testing.assert_array_equal(b_plain, base["pred_B"])

    banks, draws = fold_banks(dict(tr=tr, source_y=y, source_x=x), meta, process, held)
    plan = {k: np.concatenate([draw[k] for draw in draws]) for k in draws[0]}
    assert np.isin(plan["left"], tr).all() and np.isin(plan["right"], tr).all()
    assert len(plan["donor"]) == {4: 186, 5: 205, 6: 195}[held]
    for key in ("left", "right", "donor", "interval_id", "time", "wear", "time_fraction", "wear_fraction", "cond"):
        np.testing.assert_array_equal(plan[key], target_plan[key])
    np.testing.assert_array_equal(plan["wear_x"][:, :3], target_plan["wear_x"][:, :3])
    triplets = [spectral.Triplets(bank, boundary.audit.data(
        spectral.OUT / f"source_spectrum_T{bank.tool}.npz")) for bank in banks]

    full_x, full_v = base["source_x"], base["target_x"]
    full_scores = exp.readout(full_x, full_v, y, keys)
    np.testing.assert_allclose(full_scores, base["scores_E"], rtol=1e-6, atol=1e-6)
    # The neighbour rule uses measured overall statistics only; thresholds are locked across all arms.
    np.testing.assert_array_equal(x[:, :3], full_x[:, :3])
    np.testing.assert_array_equal(v[:, :3], full_v[:, :3])
    full_side = measured_side(exp.fuse(full_scores, w), donor_votes, cfg)
    ref0 = boundary.audit.data(boundary.CAL / "results" / f"fit_T{held}_s0.npz")
    np.testing.assert_array_equal(full_side, ref0["side"])
    print(f"T{held}: source-only A/B reproduce archive; {len(plan['donor'])} matched late positions.", flush=True)
    for seed in SEEDS:
        out = OUT / f"fold_T{held}_s{seed}.npz"
        current = boundary.OUT / f"boundary_T{held}_s{seed}.npz"
        first = boundary.CAL / "results" / f"fit_T{held}_s{seed}.npz"
        inputs = dict(script=boundary.digest(Path(__file__)), full=boundary.digest(current),
                      baseline=cfg["real_mapping"], endpoints=boundary.digest(local.old_paths(held)["F"]),
                      first_stage_archive=boundary.digest(first))
        if out.is_file() and out.with_suffix(".json").is_file():
            saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            if saved["inputs"] == inputs and saved["sha256"] == boundary.digest(out):
                print(f"T{held}, seed {seed}: verified checkpoint.", flush=True)
                continue
        orig, core, spec, steps, logs = train_source_generation(x, y, keys, banks, draws, triplets, seed)
        margins_c, before_c = augmented_scores(x, v, y, keys, w, orig, core)
        c_plain, c_common = decision_pair(votes(margins_c), b_side)
        c_base_plain, c_base_common = decision_pair(votes(before_c), b_side)

        final = boundary.audit.data(current)
        orig_full = boundary.audit.data(first)["features_mono"]
        np.testing.assert_array_equal(te, final["te"])
        np.testing.assert_array_equal(tr, final["tr"])
        np.testing.assert_array_equal(orig_full[:, :3], final["features_protected"][:, :3])
        margins_d, _ = augmented_scores(full_x, full_v, y, keys, w, orig_full, final["features_protected"][:, 3:])
        np.testing.assert_allclose(margins_d, final["margins_protected"], atol=1e-7, rtol=1e-6)
        d_plain, d_common = decision_pair(votes(margins_d), full_side)
        np.testing.assert_array_equal(d_common, boundary.decisions(final["margins_protected"], final["side"]))
        values = dict(tr=tr, te=te, donor=plan["donor"], left=plan["left"], right=plan["right"],
                      features_original=orig, protected_core=core, spectrum=spec, accepted_step=steps,
                      mean_plain=a_plain, mean_common=a_common, tucker_plain=b_plain, tucker_common=b_common,
                      generated_plain=c_plain, generated_common=c_common, full_plain=d_plain, full_common=d_common,
                      original_generator_plain=c_base_plain, original_generator_common=c_base_common)
        boundary.save_arrays(out, values, dict(held=held, seed=seed, inputs=inputs, lock=cfg,
                                               training=logs, new_core_updates=int((steps > 0).sum())))
        print(f"T{held}, seed {seed}: source generators and protected readouts complete.", flush=True)


def score():
    meta = pd.read_csv(exp.old.PACKED / "per_tool_wear_stage_labels.csv")
    reference = pd.read_csv(boundary.HERE / "全部逐文件预测.csv.gz")
    rows, preds = [], []
    for held in (4, 5, 6):
        for seed in SEEDS:
            z = boundary.audit.data(OUT / f"fold_T{held}_s{seed}.npz")
            test = meta.iloc[z["te"]]
            truth = test.stage_code.to_numpy()
            ref = reference.query("held == @held and seed == @seed").set_index("file").loc[test.file]
            np.testing.assert_array_equal(z["full_common"], ref.protected_original)
            file_rows = dict(tool=held, seed=seed, file=test.file.to_numpy(), truth=truth)
            for rule in ("plain", "common"):
                for arm in ARMS:
                    key = arm + "_" + rule
                    pred = z[key]
                    result = metrics(truth, pred)
                    np.testing.assert_allclose(result["macro"], 100*f1_score(truth, pred, average="macro"))
                    rows.append(dict(arm=arm, rule=rule, held=held, seed=seed, **result))
                    file_rows[key] = pred
                file_rows["original_generator_" + rule] = z["original_generator_" + rule]
            preds.append(pd.DataFrame(file_rows))
    detail = pd.DataFrame(rows)
    files = pd.concat(preds, ignore_index=True)
    assert len(files) == 8352 and files.file.nunique() == 2784
    assert not files.duplicated(["file", "seed"]).any()
    for arm in ("mean", "tucker"):
        for rule in ("common", "plain"):
            assert files.groupby("file")[arm + "_" + rule].nunique().eq(1).all()
    cols = ["acc", "macro", "early", "middle", "late", "early_mid", "mid_early", "mid_late", "late_mid"]
    per_tool = detail.groupby(["rule", "arm", "held"], sort=False)[cols].mean().reset_index()
    overall = per_tool.groupby(["rule", "arm"], sort=False)[cols].mean().reset_index()
    def export(df, name):
        df.to_csv(HERE / name, index=False, encoding="utf-8-sig", float_format="%.10f")
    export(files, "逐文件预测.csv.gz")
    export(detail, "逐刀逐种子.csv")
    export(per_tool, "逐刀结果.csv")
    export(overall, "四组总体指标.csv")
    print(overall[["rule","arm","acc","macro","late"]].round(5).to_string(index=False))
    print("Source-only corrected vs original GAN prediction changes",
          int((files.generated_common != files.original_generator_common).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--held", type=int, choices=[4, 5, 6])
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.held is not None:
            fit_fold(args.held)
        else:
            if not args.score_only:
                for held in (4, 5, 6):
                    fit_fold(held)
            score()
