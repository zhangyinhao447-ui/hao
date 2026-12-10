"""Audit source endpoints and score paired M2 predictions after all folds have finished."""
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
PARENT = M2 / "跨刀迁移与无监督域适应"
sys.path.insert(0, str(PARENT))
import report_adaptation as scoring

TITLES = {"direct_real": "直接迁移", "direct_interp": "直接迁移＋辅助插值",
          "adapt_real": "按阶段域适应", "adapt_repeat": "域适应＋重复实测参照",
          "adapt_interp": "域适应＋辅助插值", "adapt_interp_feedback": "辅助插值参与两轮域适应"}
PAIRS = (("adapt_real", "adapt_interp"), ("direct_real", "direct_interp"), ("adapt_real", "adapt_repeat"),
         ("adapt_repeat", "adapt_interp"), ("adapt_real", "adapt_interp_feedback"), ("adapt_interp", "adapt_interp_feedback"))
HEAD_METRICS = ["means_accuracy", "means_macro_f1", "aux_accuracy", "aux_macro_f1"]


def save(table, name):
    table.to_csv(HERE / name, index=False, encoding="utf-8-sig")


def score():
    doc = scoring.read(HERE / "protocol.json")
    signature = doc.pop("signature")
    arms = doc["arms"]
    assert signature == scoring.digest(doc) and arms == list(TITLES) and doc["heads"] == ["fused", "means", "tucker"]
    meta = pd.read_csv(M2 / "one_slice_per_run" / "per_tool_wear_stage_labels.csv").set_index("signal_row", drop=False)
    manifest = pd.read_csv(M2.parent / "多机床铣削磨损_小样本复现" / "M2" / "sample_manifest.csv")
    frames, metrics, pairs, slots, inventories = [], [], [], [], []
    keys = list(product(doc["tools"], doc["shots"], doc["draws"]))
    assert len(keys) == 27 and all((HERE / "folds" / f"T{h}_k{k}_s{s}.npz").is_file() for h, k, s in keys)
    for held, shots, draw in keys:
        key = dict(held=held, shots=shots, budget=shots*6, draw=draw)
        with np.load(HERE / "folds" / f"T{held}_k{shots}_s{draw}.npz", allow_pickle=False) as z:
            assert z["signature"].item() == signature and z["arms"].tolist() == arms and z["heads"].tolist() == doc["heads"]
            sampled = manifest[(manifest.tool != held) & (manifest.sample_seed == draw) & (manifest.draw_order <= shots)]
            group = sampled.groupby(["tool", "stage_code"]).size()
            assert len(group) == 6 and group.eq(shots).all()
            np.testing.assert_array_equal(z["tr"], np.sort(sampled.signal_row))
            np.testing.assert_array_equal(z["ev"], meta.index[meta.tool == held])
            parts = pd.DataFrame({k: z[k] for k in ("slot", "a", "b", "ref", "lam", "stage", "tier", "weight")})
            assert parts.slot.is_unique and parts.lam.between(.2, .8).all() and parts.weight.gt(0).all()
            for label in ("a", "b", "ref"):
                assert parts[label].isin(z["tr"]).all()
                np.testing.assert_array_equal(meta.loc[parts[label], "stage_code"], parts.stage)
                parts[label + "_file"] = meta.loc[parts[label], "file"].to_numpy()
            assert (meta.loc[parts.a, "tool"].to_numpy() != meta.loc[parts.b, "tool"].to_numpy()).all()
            assert (parts.ref != parts.a).all() and (parts.ref != parts.b).all()
            assert len(z["core"]) == len(parts) and np.isfinite(z["core"]).all()
            slots.append(parts.assign(**key))
            amount, source_mass = parts.weight.sum(), float(z["real_weight"])
            assert amount <= .1*source_mass + 1e-8
            inv = dict(**key, n_interp=len(parts), mass=amount, mass_pct=100*amount/source_mass,
                       strong=int((parts.tier == 2).sum()), weak=int((parts.tier == 1).sum()),
                       **{f"stage_{c}": int((parts.stage == c).sum()) for c in range(3)})
            traces = json.loads(z["traces"].item())
            last = {k: dict(zip(v[-1]["indices"], v[-1]["pseudo"])) for k, v in traces.items()}
            a, b = last["real"], last["feedback"]
            inventories.append(dict(**inv, target_real=len(a), target_feedback=len(b),
                                    target_set_changed=len(a.keys() ^ b.keys()),
                                    target_label_changed=sum(a[i] != b[i] for i in a.keys() & b.keys())))
            frame = meta.loc[z["ev"], ["signal_row", "file", "run", "stage_code"]].reset_index(drop=True).assign(**key)
            pred, admitted = z["pred"], z["admitted"]
        y = frame.stage_code.to_numpy()
        result = {}
        for i, arm in enumerate(arms):
            fused, means, aux = pred[i]
            frame[arm], frame[arm + "_means"], frame[arm + "_aux"] = fused, means, aux
            frame[arm + "_admitted"] = admitted[i]
            assert np.all((fused == means) | admitted[i]) and np.isin(pred[i], [0, 1, 2]).all()
            primary = scoring.counts(y, fused)
            heads = [scoring.counts(y, h) for h in (means, aux)]
            result[arm] = dict(**primary, **dict(zip(HEAD_METRICS, [h[m] for h in heads for m in ("accuracy", "macro_f1")])),
                               admitted=int(admitted[i].sum()), fusion_changes=int((means != fused).sum()))
            metrics.append(dict(**key, arm=arm, **result[arm]))
        for ref, arm in PAIRS:
            original, changed = frame[ref].to_numpy(), frame[arm].to_numpy()
            a, b = original == y, changed == y
            gained, lost = int((~a & b).sum()), int((a & ~b).sum())
            diffs = {f"delta_{m}": result[arm][m] - result[ref][m] for m in [*scoring.METRICS, *HEAD_METRICS]}
            np.testing.assert_allclose(diffs["delta_accuracy"], 100*(gained-lost)/len(y), atol=1e-12)
            main_changes = int((frame[ref+"_means"] != frame[arm+"_means"]).sum())
            if arm != "adapt_interp_feedback":
                assert main_changes == 0
            pairs.append(dict(**key, reference=ref, arm=arm, gained=gained, lost=lost,
                              wrong_to_wrong=int((~a & ~b & (original != changed)).sum()), main_changed=main_changes,
                              aux_changed=int((frame[ref+"_aux"] != frame[arm+"_aux"]).sum()), **diffs))
        frames.append(frame)
    pred = pd.concat(frames, ignore_index=True)
    id_cols = ["held", "shots", "draw", "signal_row"]
    assert len(pred) == 25056 and not pred.duplicated(id_cols).any() and pred.groupby("signal_row").size().eq(9).all()
    old = pd.read_csv(PARENT / "逐文件预测.csv.gz", usecols=[*id_cols, "stage_code", "identity__none", "identity__conditional"])
    check = pred.merge(old, on=[*id_cols, "stage_code"], validate="one_to_one")
    assert len(check) == len(pred) and check.direct_real.eq(check.identity__none).all() and check.adapt_real.eq(check.identity__conditional).all()
    scored, paired, inventory = map(pd.DataFrame, (metrics, pairs, inventories))
    save(pred, "逐文件预测.csv.gz")
    save(scored, "逐划分指标.csv")
    save(paired, "逐划分配对变化.csv")
    save(pd.concat(slots, ignore_index=True), "插值来源.csv")
    save(inventory, "逐划分插值数量与权重.csv")
    edits = pred.loc[pred.adapt_real != pred.adapt_interp, [*id_cols, "budget", "file", "run", "stage_code",
                                                           "adapt_real_means", "adapt_real", "adapt_interp",
                                                           "adapt_real_aux", "adapt_interp_aux",
                                                           "adapt_real_admitted", "adapt_interp_admitted"]].copy()
    edits["outcome"] = np.select([edits.stage_code == edits.adapt_interp, edits.stage_code == edits.adapt_real],
                                 ["纠正", "新增误判"], default="错到另一类")
    save(edits, "固定域适应下的插值改判.csv")
    agg = {**dict.fromkeys([*scoring.METRICS, *HEAD_METRICS], "mean"),
           **dict.fromkeys([*scoring.CELLS, "admitted", "fusion_changes"], "sum")}
    summaries = []
    for group, name in [(["arm"], "总体指标"), (["arm", "held"], "逐刀指标"), (["arm", "budget"], "分预算指标")]:
        table = scored.groupby(group, sort=False).agg(agg)
        save(table.reset_index(), name+".csv")
        summaries.append(table)
    return summaries, paired, inventory, edits


def score_pair(row):
    return f"{row.accuracy:.4f} / {row.macro_f1:.4f}"


def render():
    (overall, tools, budgets), paired, bank, edits = score()
    ref, arm = "adapt_real", "adapt_interp"
    base, result, feedback = (overall.loc[a] for a in (ref, arm, "adapt_interp_feedback"))
    diff = result - base
    primary = paired[(paired.reference == ref) & (paired.arm == arm)]
    lines = ["# M2 小样本条件下的 Tucker 辅助分支纯插值实验", "",
             f"按阶段域适应的准确率 / Macro-F1 为 {score_pair(base)}%，辅助分支加插值后为 {score_pair(result)}%。"
             f"在同样的源刀和测试文件上，两项变化 {diff.accuracy:+.4f}、{diff.macro_f1:+.4f} 个百分点。", "",
             "## 实验条件", "",
             "T4、T5、T6 轮流整刀测试。按各刀上轮的磨损分界标注早、中、晚期，每个加工文件取同一段稳定切削的 4,096 点。"
             "每把源刀每阶段用 8、16、32 个真实文件，对应 48、96、192 个有标签训练文件。"
             "使用 42、2026、3407 三个抽样种子。轮换三把刀共 27 个配对划分，每个划分测试 928 个文件。"
             "表中先算每个划分的指标，再等权平均。Macro-F1 对三个阶段等权。", "",
             "插值只使用两把源刀。按相同磨损阶段、相近加工进度、刀路位置和进给条件选两个不同源刀上的端点。"
             "扣除源刀估计的加工背景后，用 0.2 至 0.8 的系数混合两个端点的残差，再加回同阶段实测参照的背景。"
             "根据两把源刀的分类支持和邻近真实样本筛选候选，仅将其 Tucker 核心以低权重加入辅助 SVM。"
             "每阶段插值数量最多占该阶段真实源样本的 25%，训练权重最多占 10%。"
             "历史 GAN 对照还按 GAN 生成样本的质量配平入选样本。本轮按插值样本自身的源刀证据筛选，每个源刀抽样对应一次固定抽取。", "",
             "主对照使用上轮固定的按阶段域适应。用真实源刀训练的两个分支和近邻图在匿名目标池中选取一致样本，"
             "估计两轮阶段偏移。插值核心与同阶段真实核心使用相同偏移。两组共享每个文件的三均值得分、两轮目标样本选择、"
             "源刀真实近邻投票、Tucker 投影和改判门槛。目标刀的 928 个文件只以匿名特征参与批量适应，阶段标签用于事后评分。"
             "直接迁移组逐文件预测。另做同数同权的重复实测参照对照，以及让增强后的辅助分支参与两轮目标样本筛选的对照。", "",
             "## 融合和单分支成绩", "",
             "| 方法 | 融合准确率 % | 融合 Macro-F1 % | 三均值准确率 / Macro-F1 % | Tucker 准确率 / Macro-F1 % |",
             "|---|---:|---:|---:|---:|"]
    for name, title in TITLES.items():
        r = overall.loc[name]
        lines.append(f"| {title} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {r.means_accuracy:.4f} / {r.means_macro_f1:.4f} | "
                     f"{r.aux_accuracy:.4f} / {r.aux_macro_f1:.4f} |")
    lines += ["", f"27 个划分共入选 {bank.n_interp.sum()} 个插值训练样本（含重复划分），平均每个划分 "
              f"{bank.n_interp.mean():.2f} 个，范围 {bank.n_interp.min()} 至 {bank.n_interp.max()} 个。"
              f"插值权重平均为真实源样本总权重的 {bank.mass_pct.mean():.2f}%。", "",
              "## 主对照按测试刀和训练预算分解", "",
              "表中成对分数为准确率 / Macro-F1（%）。误判按同一文件和划分累计，每把刀的每个文件重复评分九次。", "",
              "| 测试刀 | 域适应 | 域适应＋辅助插值 | 纠正 / 新增 | 早→中次数 | 中→早次数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for t in (4, 5, 6):
        a, b = tools.loc[(ref, t)], tools.loc[(arm, t)]
        p = primary[primary.held == t]
        lines.append(f"| T{t} | {score_pair(a)} | {score_pair(b)} | {p.gained.sum()} / {p.lost.sum()} | "
                     f"{int(a.n_01)} → {int(b.n_01)} | {int(a.n_10)} → {int(b.n_10)} |")
    lines += ["", "| 有标签训练文件 | 每划分平均插值数 | 域适应 | 域适应＋辅助插值 | 准确率变化（百分点） | Macro-F1 变化（百分点） |",
              "|---:|---:|---:|---:|---:|---:|"]
    for budget in (48, 96, 192):
        a, b = budgets.loc[(ref, budget)], budgets.loc[(arm, budget)]
        n = bank.loc[bank.budget == budget, "n_interp"].mean()
        lines.append(f"| {budget} | {n:.2f} | {score_pair(a)} | {score_pair(b)} | {b.accuracy-a.accuracy:+.4f} | {b.macro_f1-a.macro_f1:+.4f} |")
    lines += ["", "## 配对改判与反馈", "",
              "| 参照 → 比较项 | 准确率差（百分点） | Macro-F1 差（百分点） | 准确率升 / 平 / 降 | 纠正 / 新增误判 | 主分支 / 辅助分支改判次数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for (a, b), p in paired.groupby(["reference", "arm"], sort=False):
        d = p.delta_accuracy
        freq = f"{(d>1e-10).sum()} / {(d.abs()<=1e-10).sum()} / {(d< -1e-10).sum()}"
        lines.append(f"| {TITLES[a]} → {TITLES[b]} | {d.mean():+.4f} | {p.delta_macro_f1.mean():+.4f} | {freq} | "
                     f"{p.gained.sum()} / {p.lost.sum()} | {p.main_changed.sum()} / {p.aux_changed.sum()} |")
    gate_flips = (edits.adapt_real_aux == edits.adapt_interp_aux) & (edits.adapt_real_admitted != edits.adapt_interp_admitted)
    new_errors = edits[edits.outcome == "新增误判"]
    middle = new_errors[new_errors.stage_code == 1]
    lines += ["", f"固定阶段校正时，辅助分支的独立预测改变 {primary.aux_changed.sum()} 次，最终融合改变 "
              f"{len(edits)} 次，涉及 {edits.file.nunique()} 个不同文件。其中 {gate_flips.sum()} 个文件的辅助首选类别相同，"
              "辅助分数间距的变化使改判门槛的放行结果发生翻转。"
              f"{len(new_errors)} 次新增误判中，{(middle.adapt_interp == 0).sum()} 次把中期判成早期，"
              f"{(middle.adapt_interp == 2).sum()} 次把中期判成晚期。", "",
              "开启反馈后，增强辅助分支还会改变参与估计阶段中心的样本或其置信度，"
              f"此时融合结果为 {score_pair(feedback)}%。三把刀是本轮的独立测试个体。", "",
              "[训练入口](run_interpolation.py) · [评分入口](report_interpolation.py) · [实验协议](protocol.json) · "
              "[源刀插值端点、参照与权重](插值来源.csv) · [逐划分入训数量](逐划分插值数量与权重.csv)", "",
              "[总体指标](总体指标.csv) · [逐刀指标](逐刀指标.csv) · [分预算指标](分预算指标.csv) · "
              "[逐划分配对变化](逐划分配对变化.csv) · [发生改判的文件](固定域适应下的插值改判.csv) · [全部逐文件预测](逐文件预测.csv.gz)", ""]
    (HERE / "M2辅助分支纯插值结果.md").write_text("\n".join(lines), encoding="utf-8")
    print(overall[["accuracy", "macro_f1", *HEAD_METRICS]].round(4).to_string())


if __name__ == "__main__":
    render()
