"""Audit the saved M2 file-level predictions and render the traditional baseline report."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "one_slice_per_run" / "per_tool_wear_stage_labels.csv"
OLD = HERE.parent.parent / "多机床铣削磨损_小样本复现" / "M2"
MODELS = {
    "logit":"逻辑回归", "lda":"收缩 LDA", "knn":"k 近邻",
    "linear_svm":"线性 SVM", "rbf_svm":"RBF-SVM", "rf":"随机森林",
}
TITLES = {"middle_only":"恒判中期", "original_svm":"原三均值 SVM（源刀校准）"}
for prefix, view in (("means", "三向均值"), ("stats28", "28 维时域")):
    TITLES.update({f"{prefix}_{key}":f"{view}＋{name}" for key, name in MODELS.items()})


def audit(folds):
    p = pd.read_csv(HERE/"逐文件预测.csv.gz")
    meta = pd.read_csv(LABELS).sort_values("signal_row").reset_index(drop=True)
    cols = ["file","run","stage_code"]
    pd.testing.assert_frame_equal(meta.iloc[p.signal_row][cols].reset_index(drop=True), p[cols])
    np.testing.assert_array_equal(meta.tool.to_numpy()[p.signal_row], p.held)
    assert len(p) == 25056 and p.groupby("signal_row").size().eq(9).all()
    measurements = folds.set_index(["held","budget","draw","arm"])
    assert len(measurements) == 27*len(TITLES) and measurements.index.is_unique
    for (h,k,s), files in p.groupby(["held","budget","draw"]):
        assert len(files) == files.signal_row.nunique() == 928
        truth = files.stage_code.to_numpy()
        for arm in TITLES:
            pred = files[arm].to_numpy()
            row = measurements.loc[(h,k,s,arm)]
            cm = confusion_matrix(truth, pred, labels=[0,1,2])
            np.testing.assert_array_equal(cm.ravel(), [row[f"n_{i}{j}"] for i in range(3) for j in range(3)])
            rates = [accuracy_score(truth,pred), f1_score(truth,pred,average="macro",zero_division=0),
                     balanced_accuracy_score(truth,pred), *recall_score(truth,pred,average=None,labels=[0,1,2]),
                     np.mean(pred[truth==0]==1), np.mean(pred[truth==1]==0)]
            np.testing.assert_allclose([row.accuracy,row.macro_f1,row.balanced_accuracy,row.early_recall,
                                        row.mid_recall,row.late_recall,row.early_to_mid,row.mid_to_early],
                                       100*np.array(rates), rtol=0, atol=1e-10)
    keys = ["held","budget","draw","signal_row"]
    archived = pd.read_csv(OLD/"predictions.csv.gz", usecols=["tool","budget","draw","signal_row","gan_seed","means"])
    prior = archived.loc[archived.gan_seed.eq(42)].rename(columns={"tool":"held"}).set_index(keys).sort_index()
    current = p.set_index(keys).sort_index()
    pd.testing.assert_index_equal(prior.index,current.index)
    np.testing.assert_array_equal(prior.means,current.original_svm)
    return len(current)


def render():
    folds = pd.read_csv(HERE/"逐划分指标.csv")
    n = audit(folds)
    overall = pd.read_csv(HERE/"总体指标.csv").set_index("arm")
    by_tool = pd.read_csv(HERE/"逐刀指标.csv").set_index(["arm","held"])
    by_budget = pd.read_csv(HERE/"分预算指标.csv").set_index(["arm","budget"])
    measurable = overall.drop(index=["middle_only","original_svm"])
    best_f = measurable.macro_f1.idxmax()
    best_a = measurable.accuracy.idxmax()
    reference = "original_svm"
    focus = list(dict.fromkeys((best_f,best_a,reference)))
    b, old = overall.loc[best_f], overall.loc[reference]
    def scores(row):
        return f"{row.accuracy:.4f} / {row.macro_f1:.4f}"
    lines = [
        "# M2 传统分类基线实验", "",
        f"12 组普通分类器与特征组合中，{TITLES[best_f]} 的平均 Macro-F1 最高，为 {b.macro_f1:.4f}%。"
        f"按准确率排序，首位为{TITLES[best_a]}，达到 {overall.loc[best_a].accuracy:.4f}%。"
        f"原三均值 SVM（源刀校准）重算为 {scores(old)}（准确率 / Macro-F1，%）。", "",
        "## 数据和划分", "",
        "T4、T5、T6 各有 928 个真实文件。沿用每刀磨损曲线的两个分界，T4 为 42 / 99 µm，"
        "T5 为 39 / 102 µm，T6 为 47 / 99 µm。早、中、晚期分别有 114、2,085、585 个文件。"
        "每个文件沿用中央稳定切削区的 4,096 点。按整刀留出，两把源刀每刀每阶段无放回抽 8、16、32 个，"
        "每折真实训练量为 48、96、192。每档使用 42、2026、3407 三个真实抽样种子，形成 27 个划分。"
        "合计有三把独立物理刀具。各组使用完全相同的训练文件和完整测试刀。", "",
        "两种输入分别是三向带符号平均力，以及 28 个时域统计量。后者对 Fx、Fy、Fz 和逐点合力模长"
        "各取均值、标准差、均方根、平均绝对值、5% 分位数、中位数、95% 分位数。"
        "逐文件计算特征，训练集与测试集均只用实测文件。刀号、加工序号、累计接触时间和 VB 均未作为分类信号输入。", "",
        "6 种通用分类器在每个预算内用源刀 A 训练、B 验证，再反向验证，按两个方向的 Macro-F1 均值选参数。"
        "标准化仅拟合当次训练行，随机森林使用原尺度。用两把源刀重训后，每个留出文件单独预测一次。"
        "原有的源刀校准 SVM 另按历史规则重选参数及有序边界或 RBF 组合。它还使用源刀已抽中文件的加工序号计算原协议的间距权重。"
        "所有结果按测试刀、预算和抽样等权。", "",
        "## 总体结果", "",
        "均为百分比。早期召回是所有真实早期文件中正确判为早期的比例。", "",
        "| 分类器 | 三均值准确率 | 三均值 Macro-F1 | 三均值早期召回 | 28 维准确率 | 28 维 Macro-F1 | 28 维早期召回 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for key,title in MODELS.items():
        vals = [overall.loc[f"{v}_{key}",metric] for v in ("means","stats28") for metric in ("accuracy","macro_f1","early_recall")]
        lines.append("| "+title+" | "+" | ".join(f"{x:.4f}" for x in vals)+" |")
    lines += ["", "| 参照 | 准确率 | Macro-F1 | 早期召回 |","|---|---:|---:|---:|"]
    for key in ("middle_only",reference):
        row = overall.loc[key]
        lines.append(f"| {TITLES[key]} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.early_recall:.4f} |")
    lines += ["", "## 按测试刀与训练预算", "",
              "两个表展示总体 Macro-F1 或准确率领先的通用方法及原 SVM。全方法结果见文末数据表。", "",
              "| 方法 | T4 准确率 / Macro-F1 | T5 准确率 / Macro-F1 | T6 准确率 / Macro-F1 |",
              "|---|---:|---:|---:|"]
    for key in focus:
        lines.append("| "+TITLES[key]+" | "+" | ".join(scores(by_tool.loc[(key,t)]) for t in (4,5,6))+" |")
    lines += ["","| 方法 | 48 个训练文件 | 96 个训练文件 | 192 个训练文件 |","|---|---:|---:|---:|"]
    for key in focus:
        lines.append("| "+TITLES[key]+" | "+" | ".join(scores(by_budget.loc[(key,k)]) for k in (48,96,192))+" |")
    lines += ["", "## 早期误判", "", "每把刀的每个文件在三个预算和三个抽样种子下重复评分 9 次。以下计数按预测次数汇总。",
              "", "| 方法 | 留出刀 | 早期召回 % | 早→中 / 真实早期次数 | 早→晚次数 | 中→早 / 真实中期次数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key in focus:
        for t in (4,5,6):
            q = by_tool.loc[(key,t)]
            ne = int(q.n_00+q.n_01+q.n_02)
            nm = int(q.n_10+q.n_11+q.n_12)
            lines.append(f"| {TITLES[key]} | T{t} | {q.early_recall:.4f} | {int(q.n_01)} / {ne} | "
                         f"{int(q.n_02)} | {int(q.n_10)} / {nm} |")
    pair = folds.pivot(index=["held","budget","draw"], columns="arm", values="macro_f1")
    diff = pair[best_f]-pair[reference]
    lines += ["", f"{TITLES[best_f]} 相对原 SVM 的平均准确率差为 {b.accuracy-old.accuracy:+.4f} 个百分点，"
              f"Macro-F1 差为 {b.macro_f1-old.macro_f1:+.4f} 个百分点。按同一真实划分配对，Macro-F1 在 "
              f"{int((diff>1e-10).sum())} 个划分较高、{int((diff.abs()<=1e-10).sum())} 个相同、"
              f"{int((diff< -1e-10).sum())} 个较低。总体排名描述此次比较，三个随机种子重复使用同一把留出刀。", "",
              f"共独立核验 {n:,} 条文件与划分的组合，每项逐划分指标均与逐文件预测重新计算的结果一致。"
              "原三均值 SVM 的全部测试预测也与归档一致。", "",
              "[等权总表](总体指标.csv) · [逐刀](逐刀指标.csv) · [分预算](分预算指标.csv) · "
              "[逐划分及混淆矩阵](逐划分指标.csv) · [逐文件预测](逐文件预测.csv.gz) · "
              "[源刀选参记录](源刀选参.json) · [实验协议和参数网格](protocol.json) · [实验入口](run_baselines.py)", ""]
    (HERE/"M2传统基线实验结果.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Verified {n} file/split combinations × {len(TITLES)} methods against independent sklearn scores.")


if __name__ == "__main__":
    render()
