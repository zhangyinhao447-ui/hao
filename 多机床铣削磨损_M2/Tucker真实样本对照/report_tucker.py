"""Score each real-only arm and trace every M2 fusion change to its source test file."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
TITLES = {"means":"三均值 SVM", "tucker_only":"仅 Tucker 辅助 SVM", "flat_only":"仅完整波动特征辅助 SVM",
          "means_flat":"三均值＋完整波动分支", "means_tucker":"三均值＋Tucker 分支"}
PAIRS = (("means", "means_tucker"), ("means", "means_flat"), ("means_flat", "means_tucker"))
ENDPOINTS = ("accuracy","macro_f1","early_recall","mid_recall","late_recall")
CELLS = [f"n_{i}{j}" for i, j in product(range(3), repeat=2)]


def summarize_predictions():
    protocol = json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
    meta = pd.read_csv(M2/"one_slice_per_run"/"per_tool_wear_stage_labels.csv").set_index("signal_row", drop=False)
    manifest = pd.read_csv(M2.parent/"多机床铣削磨损_小样本复现"/"M2"/"sample_manifest.csv")
    folds, scores, differences, selections = [], [], [], []
    for held, shots, seed in product(protocol["tools"], protocol["shots"], protocol["draws"]):
        key = dict(held=held, shots=shots, budget=6*shots, draw=seed)
        with np.load(HERE/"folds"/f"T{held}_k{shots}_s{seed}.npz", allow_pickle=False) as file:
            assert file["signature"].item() == protocol["signature"] and file["arms"].tolist() == list(TITLES)
            subset = manifest[(manifest.tool!=held) & (manifest.draw_order<=shots) & (manifest.sample_seed==seed)]
            np.testing.assert_array_equal(file["tr"], np.sort(subset.signal_row))
            np.testing.assert_array_equal(file["ev"], meta.index[meta.tool==held])
            frame = meta.loc[file["ev"], ["signal_row","file","run","wear","stage_code"]].reset_index(drop=True)
            frame = frame.assign(**key, **dict(zip(TITLES, file["pred"])),
                                 admitted_tucker=file["admitted_tucker"], admitted_flat=file["admitted_flat"])
            selections.append(dict(**key, **json.loads(file["selection"].item())))
        assert len(frame) == 928 and frame.signal_row.is_unique
        truth = frame.stage_code.to_numpy()
        fold_metrics = {}
        for arm in TITLES:
            pred = frame[arm].to_numpy()
            cm = confusion_matrix(truth, pred, labels=[0,1,2])
            support, correct = cm.sum(1), cm.diagonal()
            result = dict(accuracy=100*accuracy_score(truth,pred), macro_f1=100*f1_score(truth,pred,average="macro"),
                          **dict(zip(ENDPOINTS[2:], 100*correct/support)), **dict(zip(CELLS, cm.ravel())))
            np.testing.assert_allclose(result["macro_f1"], 100*np.mean(2*correct/(support+cm.sum(0))), atol=1e-12)
            fold_metrics[arm] = result
            scores.append(dict(**key, arm=arm, **result))
        for ref, arm in PAIRS:
            a, b = frame[ref].to_numpy(), frame[arm].to_numpy()
            diff, before, after = a!=b, a==truth, b==truth
            gained, lost = int((~before & after).sum()), int((before & ~after).sum())
            delta = {f"delta_{m}": fold_metrics[arm][m]-fold_metrics[ref][m] for m in ENDPOINTS}
            np.testing.assert_allclose(delta["delta_accuracy"], 100*(gained-lost)/len(frame), atol=1e-12)
            differences.append(dict(**key, reference=ref, arm=arm, changed=int(diff.sum()), gained=gained,
                                    lost=lost, wrong_to_wrong=int((diff & ~before & ~after).sum()), **delta))
        folds.append(frame)
    pred = pd.concat(folds,ignore_index=True)
    assert len(pred) == 25056 and pred.groupby("signal_row").size().eq(9).all()
    fields = ["held","shots","draw","signal_row"]
    old = pd.read_csv(M2/"传统基线"/"逐文件预测.csv.gz",usecols=[*fields,"original_svm","stage_code"])
    verified = pred.merge(old, on=[*fields,"stage_code"], validate="one_to_one")
    assert len(verified) == len(pred) and verified.means.eq(verified.original_svm).all()
    pred.to_csv(HERE/"逐文件预测.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    scored, paired = pd.DataFrame(scores), pd.DataFrame(differences)
    scored.to_csv(HERE/"逐划分指标.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(HERE/"逐划分配对变化.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for keys,name in ((["arm"],"总体指标"),(["arm","held"],"逐刀指标"),(["arm","budget"],"分预算指标")):
        group = scored.groupby(keys,sort=False).agg({**{c:"mean" for c in ENDPOINTS}, **{c:"sum" for c in CELLS}})
        group.to_csv(HERE/(name+".csv"),encoding="utf-8-sig")
        summaries.append(group)
    (HERE/"源刀入选设置.json").write_text(json.dumps(selections,ensure_ascii=False,indent=2),encoding="utf-8")
    edits = pred[pred.means!=pred.means_tucker].copy()
    assert edits.admitted_tucker.all()
    edits["outcome"] = np.select([edits.means_tucker==edits.stage_code, edits.means==edits.stage_code],
                                 ["纠正原误判","新增误判"],default="错到另一类")
    edits.to_csv(HERE/"Tucker逐文件改判.csv",index=False,encoding="utf-8-sig")
    return summaries, paired, edits, selections, pred


def result(row):
    return f"{row.accuracy:.4f} / {row.macro_f1:.4f}"


def render():
    (overall, by_tool, by_budget), pairs, edits, choices, pred = summarize_predictions()
    primary, fused, flat = (overall.loc[k] for k in ("means","means_tucker","means_flat"))
    change = pairs[(pairs.reference=="means") & (pairs.arm=="means_tucker")]
    ranks = Counter(tuple(c["rank"]) for c in choices)
    rank_text = "、".join(f"{'×'.join(map(str,r))}（{n} 个划分）" for r,n in sorted(ranks.items()))
    aux_gain = overall.loc["tucker_only"] - overall.loc["flat_only"]
    lines = ["# M2 真实样本 Tucker 波动分支配对实验", "",
             f"三均值 SVM 的准确率 / Macro-F1 为 {result(primary)}%，加入 Tucker 辅助分支后为 {result(fused)}%。"
             f"两项分别变化 {fused.accuracy-primary.accuracy:+.4f}、{fused.macro_f1-primary.macro_f1:+.4f} 个百分点。", "",
             "## 实验条件", "",
             "沿用 M2 的逐刀早中 / 中晚分界，T4 为 42 / 99 µm，T5 为 39 / 102 µm，T6 为 47 / 99 µm。"
             "每把留出刀有 928 个文件，每个文件取同一稳定切削片的 4,096 点。每把源刀每阶段抽 8、16、32 个"
             "真实文件，两把源刀合计 48、96、192 个。每档使用 42、2026、3407 三个真实抽样种子。"
             "三把刀轮流留出，共 27 个划分，每个文件在 9 个预算与种子组合中评分。全部训练样本来自实测文件。", "",
             "主分支沿用上轮的源刀校准三均值 SVM。辅助分支先按文件去掉三向整段均值，再在每个轴的 7 个"
             "重叠短窗与 1 个整段窗提取对数 RMS、64 个倒谱系数和相对整段的局部均值，得到 3×66×8 张量。"
             "投影按源刀与阶段均衡赋权，在实测源刀的相近工况下比较阶段差异，提取在两个源刀方向上都得到支持的变化。"
             "保留三条物理轴，在描述量与时间窗维度学习低秩投影，用辅助 RBF-SVM 判别。"
             f"各折基础秩重选结果为 {rank_text}。", "",
             "每个划分只在当次预算内的两把源刀上重新选择秩、SVM 设置、分支参数与改判门槛。"
             "主分支前两类得分接近、辅助分支支持主分支第二候选、两把源刀的真实近邻也支持时才允许融合改判。"
             "早期改判中期使用更严格的候选门槛。留出刀的阶段进入离线评分。", "",
             "完整波动对照将同一个张量展开成 1,584 个输入。它与 Tucker 共享在源刀上选定的 SVM 惩罚参数、"
             "随维数归一化的核宽度因子、特征加权指数和解码方式，各自根据其表示重算尺度与近邻，"
             "在相同源刀样本上分别选择融合门槛。该对照衡量相同读出设置下替换表示的效果。", "",
             "## 三刀等权结果", "",
             "| 方法 | 准确率 % | Macro-F1 % | 早期召回 % | 中期召回 % | 晚期召回 % |",
             "|---|---:|---:|---:|---:|---:|"]
    for k in ("means","flat_only","tucker_only","means_flat","means_tucker"):
        lines.append("| "+TITLES[k]+" | "+" | ".join(f"{overall.loc[k,m]:.4f}" for m in ENDPOINTS)+" |")
    lines += ["", f"单独使用波动特征时，Tucker 投影相对完整向量的准确率和 Macro-F1 分别变化 "
              f"{aux_gain.accuracy:+.4f}、{aux_gain.macro_f1:+.4f} 个百分点。"
              f"在同一主分支上，Tucker 融合相对完整波动融合的准确率差为 {fused.accuracy-flat.accuracy:+.4f} 个百分点，"
              f"Macro-F1 差为 {fused.macro_f1-flat.macro_f1:+.4f} 个百分点。", "",
              "## 各把测试刀与各档预算", "", "表中成对数值为准确率 / Macro-F1（%）。纠正与新增均为相同文件与划分下的配对次数。",
              "", "| 测试刀 | 仅三均值 | 三均值＋完整波动 | 三均值＋Tucker | Tucker 纠正 / 新增 | 早→中次数（基线→Tucker） | 中→早次数（基线→Tucker） |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for t in (4,5,6):
        a, f, b = [by_tool.loc[(k,t)] for k in ("means","means_flat","means_tucker")]
        changes = change[change.held==t]
        lines.append(f"| T{t} | {result(a)} | {result(f)} | {result(b)} | {changes.gained.sum()} / "
                     f"{changes.lost.sum()} | {int(a.n_01)} → {int(b.n_01)} | {int(a.n_10)} → {int(b.n_10)} |")
    lines += ["","| 真实训练文件 | 仅三均值 | 三均值＋完整波动 | 三均值＋Tucker | Tucker 纠正 / 新增 |",
              "|---:|---:|---:|---:|---:|"]
    for budget in (48,96,192):
        group = change[change.budget==budget]
        scores = [result(by_budget.loc[(k,budget)]) for k in ("means","means_flat","means_tucker")]
        lines.append(f"| {budget} | "+" | ".join(scores)+f" | {group.gained.sum()} / {group.lost.sum()} |")
    lines += ["", "## 逐文件改判", "",
              f"共 25,056 次留出文件评分。Tucker 分支改变主分支 {len(edits)} 次，涉及 {edits.file.nunique()} 个不同文件，"
              f"其中纠正 {change.gained.sum()} 次、新增错误 {change.lost.sum()} 次、由错类变到另一错类 {change.wrong_to_wrong.sum()} 次。"
              f"全体早期文件合计 1,026 次重复评分，早→中由 {int(primary.n_01)} 次变为 {int(fused.n_01)} 次。"
              f"中期文件合计 18,765 次重复评分，中→早由 {int(primary.n_10)} 次变为 {int(fused.n_10)} 次。", "",
              "| 真实阶段 | 主分支 → Tucker 融合 | 次数 | 不同文件数 |","|---|---|---:|---:|"]
    stages = ("早期","中期","晚期")
    for (y,a,b), group in edits.groupby(["stage_code","means","means_tucker"]):
        lines.append(f"| {stages[y]} | {stages[a]} → {stages[b]} | {len(group)} | {group.file.nunique()} |")
    t5 = edits[edits.held==5]
    t6_early = edits[(edits.held==6) & (edits.stage_code==0) & (edits.means_tucker==0)]
    early_groups = t6_early.groupby(["budget","draw"]).size()
    breakdown = "、".join(f"训练 {budget} 个文件、抽样种子 {seed} 时纠正 {n} 次" for (budget,seed),n in early_groups.items())
    lines += ["", f"T5 共纠正 {(t5.stage_code==t5.means_tucker).sum()} 次，其中 "
              f"{((t5.stage_code==2) & (t5.means==1) & (t5.means_tucker==2)).sum()} 次把误判为中期的晚期文件判回晚期。"
              f"T6 的早期纠正集中于以下划分，{breakdown}。"]
    lines += ["", "| 相同划分上的比较 | 准确率升 / 平 / 降 | Macro-F1 升 / 平 / 降 |",
              "|---|---:|---:|"]
    for ref, arm in PAIRS:
        group = pairs[(pairs.reference==ref) & (pairs.arm==arm)]
        rec = []
        for metric in ("delta_accuracy","delta_macro_f1"):
            d = group[metric]
            rec.append(f"{(d>1e-10).sum()} / {(d.abs()<=1e-10).sum()} / {(d< -1e-10).sum()}")
        lines.append(f"| {TITLES[arm]} 相对 {TITLES[ref]} | "+" | ".join(rec)+" |")
    lines += ["", f"Tucker 融合门槛共放行 {pred.admitted_tucker.sum()} 次，最终改变类别 {len(edits)} 次。"
              "三把测试刀是本实验独立的刀具数，预算与种子产生的是重复配对。", "",
              "[训练入口](run_tucker.py) · [评分入口](report_tucker.py) · [协议](protocol.json) · "
              "[总体](总体指标.csv) · [逐刀](逐刀指标.csv) · [分预算](分预算指标.csv) · "
              "[逐划分配对](逐划分配对变化.csv) · [全部改判](Tucker逐文件改判.csv) · "
              "[逐文件预测](逐文件预测.csv.gz) · [源刀参数与门槛](源刀入选设置.json)", ""]
    (HERE/"M2真实样本Tucker分支结果.md").write_text("\n".join(lines),encoding="utf-8")
    print(overall[list(ENDPOINTS)].round(4).to_string(), flush=True)
    print("Changed, gained, lost:", len(edits), change.gained.sum(), change.lost.sum(), flush=True)


if __name__ == "__main__":
    render()
