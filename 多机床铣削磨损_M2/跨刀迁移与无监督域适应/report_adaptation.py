"""Score locked M2 predictions and audit stage assignments only after target fitting."""
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
BASE = "identity__none"
LOCAL = "identity__conditional"
SELF = "identity__pseudo"
PRIMARY = "source_selected"
HEADS = ["fused", "means", "tucker"]
METRICS = ["accuracy", "macro_f1", "early_recall", "middle_recall", "late_recall"]
CELLS = [f"n_{i}{j}" for i, j in product(range(3), repeat=2)]
CHANGES = ["gained", "lost", "wrong_to_wrong"]
ALIGN_NAMES = {"identity": "保留原坐标", "mean": "整体均值对齐", "coral": "均值与协方差对齐（CORAL）"}
STAGE_NAMES = {"none": "直接分类", "conditional": "按阶段微调", "pseudo": "按阶段微调并自训练"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def csv(frame, name):
    frame.to_csv(HERE / name, index=False, encoding="utf-8-sig")


def counts(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    hits = cm.diagonal()
    recall = hits / cm.sum(1)
    accuracy = 100 * accuracy_score(y, pred)
    macro = 100 * f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    np.testing.assert_allclose(macro, 100 * (2 * hits / (cm.sum(0) + cm.sum(1))).mean(), atol=1e-12)
    return dict(accuracy=accuracy, macro_f1=macro, **dict(zip(METRICS[2:], 100 * recall)),
                **dict(zip(CELLS, cm.ravel())))


def audit_pseudo(key, arm, events, truth, selected):
    records = []
    for iteration, event in enumerate(events, 1):
        ix = np.array(event["indices"], dtype=int)
        assigned = np.array(event["pseudo"], dtype=int)
        assert len(np.unique(ix)) == len(ix) == len(assigned) and ((ix >= 0) & (ix < len(truth))).all()
        assert event["iteration"] == iteration and np.isin(assigned, [0, 1, 2]).all()
        n = np.bincount(assigned, minlength=3)
        np.testing.assert_array_equal(n, event["class_counts"])
        correct = np.bincount(assigned[truth[ix] == assigned], minlength=3)
        mass = event["pseudo_mass"]
        assert 0 <= mass <= .5 * event["source_mass"] + 1e-8
        assert arm.endswith("__pseudo") or mass == 0
        records.append(dict(**key, arm=arm, chosen=arm == selected, iteration=iteration,
                            last=iteration == len(events), assigned=len(ix), correct=int(correct.sum()),
                            source_weight=event["source_mass"], pseudo_weight=mass,
                            **{f"pred_{c}": n[c] for c in range(3)},
                            **{f"correct_{c}": correct[c] for c in range(3)}))
    return records


def score_folds():
    protocol = read(HERE / "protocol.json")
    lock = read(HERE / "源刀选择锁定.json")
    signature = protocol.pop("signature")
    assert signature == digest(protocol) == lock["protocol"]
    arms = protocol["candidates"]
    meta = pd.read_csv(M2 / "one_slice_per_run" / "per_tool_wear_stage_labels.csv").set_index("signal_row", drop=False)
    manifest = pd.read_csv(M2.parent / "多机床铣削磨损_小样本复现" / "M2" / "sample_manifest.csv")
    frames, fold_scores, branch_scores, source_scores, audits = [], [], [], [], []
    for tool, shots, draw in product(protocol["tools"], protocol["shots"], protocol["draws"]):
        key = dict(held=tool, shots=shots, budget=6 * shots, draw=draw)
        tag = f"T{tool}_k{shots}_s{draw}"
        source_path = HERE / "source_folds" / (tag + ".json")
        selection = read(source_path)
        assert sha256(source_path.read_bytes()).hexdigest() == lock["choices"][tag]["sha256"]
        assert selection["signature"] == signature and selection["key"] == [tool, shots, draw]
        selected = selection["selected"]
        winner = max(selection["source_scores"], key=lambda r: (r["robust_selection_score"], r["source_mean_f1"], -r["order"]))
        assert winner["candidate"] == selected == lock["choices"][tag]["selected"]
        source_scores.extend(dict(**key, **r, chosen=r["candidate"] == selected) for r in selection["source_scores"])
        with np.load(HERE / "folds" / (tag + ".npz"), allow_pickle=False) as z:
            assert z["signature"].item() == signature and z["lock_hash"].item() == digest(lock)
            assert z["arms"].tolist() == arms and z["heads"].tolist() == HEADS and z["selected"].item() == selected
            subset = manifest[(manifest.tool != tool) & (manifest.draw_order <= shots) & (manifest.sample_seed == draw)]
            groups = subset.groupby(["tool", "stage_code"]).size()
            assert len(groups) == 6 and groups.eq(shots).all()
            np.testing.assert_array_equal(z["tr"], np.sort(subset.signal_row))
            np.testing.assert_array_equal(z["tr"], selection["source_rows"])
            np.testing.assert_array_equal(z["ev"], meta.index[meta.tool == tool])
            assert not np.intersect1d(z["tr"], z["ev"]).size
            frame = meta.loc[z["ev"], ["signal_row", "file", "run", "stage_code"]].reset_index(drop=True).assign(**key)
            predicted, traces = z["pred"], json.loads(z["trace"].item())
        assert predicted.shape == (len(arms), 3, 928) and np.isin(predicted, [0, 1, 2]).all()
        truth = frame.stage_code.to_numpy()
        base = predicted[arms.index(BASE), 0]
        for name in [*arms, PRIMARY]:
            arm = selected if name == PRIMARY else name
            heads = predicted[arms.index(arm)]
            pred = heads[0]
            frame[name] = pred
            for head, p in zip(HEADS, heads):
                metrics = counts(truth, p)
                branch_scores.append(dict(**key, arm=name, head=head, **metrics))
                if head == "fused":
                    changes = dict(gained=((base != truth) & (pred == truth)).sum(),
                                   lost=((base == truth) & (pred != truth)).sum(),
                                   wrong_to_wrong=((base != truth) & (pred != truth) & (pred != base)).sum())
                    np.testing.assert_allclose(metrics["accuracy"] - 100 * np.mean(base == truth),
                                               100 * (changes["gained"] - changes["lost"]) / len(truth), atol=1e-12)
                    fold_scores.append(dict(**key, arm=name, selected_arm=selected, **metrics, **changes))
            if name != PRIMARY:
                audits.extend(audit_pseudo(key, arm, traces[arm], truth, selected))
        frame["source_choice"] = selected
        frames.append(frame)
    pred = pd.concat(frames, ignore_index=True)
    ids = ["held", "shots", "draw", "signal_row"]
    assert len(pred) == 25056 and pred.signal_row.nunique() == 2784 and pred.groupby("signal_row").size().eq(9).all()
    old = pd.read_csv(M2 / "Tucker真实样本对照" / "逐文件预测.csv.gz", usecols=[*ids, "stage_code", "means_tucker"])
    checked = pred.merge(old, on=[*ids, "stage_code"], validate="one_to_one")
    assert len(checked) == len(pred) and checked[BASE].eq(checked.means_tucker).all()
    csv(pred, "逐文件预测.csv.gz")
    scores, sources, audit = map(pd.DataFrame, (fold_scores, source_scores, audits))
    csv(scores, "逐划分指标.csv")
    csv(sources, "源刀选型.csv")
    csv(audit, "伪标签离线核验.csv")
    branches = pd.DataFrame(branch_scores).groupby(["arm", "head"], sort=False)[METRICS].mean()
    csv(branches.reset_index(), "分支指标.csv")
    summaries = []
    for keys, name in [(["arm"], "总体指标"), (["arm", "held"], "逐刀指标"), (["arm", "budget"], "分预算指标")]:
        reduce = {**dict.fromkeys(METRICS, "mean"), **dict.fromkeys(CELLS + CHANGES, "sum")}
        group = scores.groupby(keys, sort=False).agg(reduce)
        csv(group.reset_index(), name + ".csv")
        summaries.append(group)
    return summaries, scores, sources, audit, pred, branches


def fmt(row):
    return f"{row.accuracy:.4f} / {row.macro_f1:.4f}"


def rises(scores, arm, metric):
    values = scores.pivot(index=["held", "shots", "draw"], columns="arm", values=metric)
    d = values[arm] - values[BASE]
    return f"{(d > 1e-10).sum()} / {(d.abs() <= 1e-10).sum()} / {(d < -1e-10).sum()}"


def render():
    (overall, by_tool, by_budget), scores, sources, audits, pred, branches = score_folds()
    base, chosen, local = (overall.loc[a] for a in (BASE, PRIMARY, LOCAL))
    labels = pred.drop_duplicates("signal_row").stage_code.value_counts()
    lines = [
        "# M2 跨刀迁移与无监督域适应实验", "",
        f"三均值＋Tucker 的纯源刀迁移取得 {fmt(base)}%，由两把源刀选择适应方式后取得 {fmt(chosen)}%。"
        f"九个预设消融中，保留原坐标、只按阶段微调取得 {fmt(local)}%，"
        f"相对基线变化 {local.accuracy-base.accuracy:+.4f}、{local.macro_f1-base.macro_f1:+.4f} 个百分点。", "",
        "## 数据使用与模型", "",
        "M2 的 T4、T5、T6 轮流作测试刀。早中 / 中晚磨损分界依次为 42 / 99、39 / 102、47 / 99 µm。"
        "每次加工取稳定切削区中央 4,096 点。每把源刀、每个阶段抽 8、16 或 32 个实测文件，"
        "两源刀共 48、96 或 192 个有标签文件。每档用 42、2026、3407 三个抽样种子。", "",
        "跨刀迁移沿用上轮的源刀校准三向平均力 SVM、局部波动 Tucker 辅助 SVM 和按改判方向设置的融合门槛。"
        "在固定这套源刀参数的基础上，两源刀交换训练与验证角色，验证侧仅用该预算抽到的文件模拟无标签目标池，"
        "再用验证侧标签计算阶段 Macro-F1 与最差阶段内时间分块得分。适应配置按 Data1 的原规则选定，"
        "得分相同时依次取源刀平均 Macro-F1 更高者和网格中靠前者。27 个选择全部锁定后开始外层适应。", "",
        "适应时一次读入留出刀全部 928 个文件的匿名特征，同一批文件随后评分。接口只接收三向平均力与 Tucker 波动核心。"
        "测试刀的真实阶段、磨损量、文件名、加工顺序和加工条件均未传入适应器。"
        "打乱一个预指定划分中全部目标文件的顺序后，九种配置的预测和伪标签选择均复现。"
        "纯源刀迁移在全部 25,056 个文件与划分组合上复现上一轮的三个分支输出。", "",
        "## 从 Data1 移植的适应步骤", "",
        "1. 整体对齐有三种设置。保留原坐标、将源特征中心平移到目标特征中心，或用 CORAL 同时对齐均值和收缩协方差。"
        "两条分支分别对齐，平均力在源刀标准化坐标中变换，再还原为牛顿供原分类器读出。",
        "2. 按阶段微调时，在平均力和 Tucker 两个特征空间构建共同的 15 近邻图，两者等权。"
        "传播 20 次后，取主分支、辅助分支和图传播三方同意的目标样本，在每个预测阶段内按置信度筛选。"
        "两轮依次取候选的前 25% 和 50%。用这些样本估计各阶段的目标中心，"
        "把同阶段有标签源样本向该中心小幅平移，再重拟合两个 SVM。每次位移最多为源阶段内均方根半径的 12.5%。",
        "3. 自训练在同一阶段平移的基础上，把筛中的真实目标样本连同预测标签加入 SVM 拟合。"
        "单样本权重随置信度平方变化，伪标签总权重上限为源样本总权重的一半。"
        "最终融合只允许真实有标签源刀样本参与近邻投票。所有组均使用实测信号。", "",
        "## 九种固定配置与源刀选择", "",
        "每格为准确率 / Macro-F1（%）。先按划分计算，再对三把测试刀、三个预算和三个种子等权平均。", "",
        "| 整体对齐 | 直接分类 | 按阶段微调 | 按阶段微调并自训练 |",
        "|---|---:|---:|---:|"]
    for alg, name in ALIGN_NAMES.items():
        lines.append("| " + name + " | " + " | ".join(fmt(overall.loc[f"{alg}__{s}"]) for s in STAGE_NAMES) + " |")
    choices = sources[sources.chosen]
    hist = choices.candidate.value_counts()
    deviating = choices[choices.candidate != BASE]
    picked = "、".join(f"T{t}（训练 {budget} 个文件，种子 {' 和 '.join(map(str, rows.draw))}）"
                      for (t, budget), rows in deviating.groupby(["held", "budget"]))
    source_metric = sources.pivot(index=["held", "shots", "draw"], columns="candidate", values="robust_selection_score")
    source_delta = source_metric[LOCAL] - source_metric[BASE]
    lines += ["", f"预先指定的源刀选型流程获得 {fmt(chosen)}%。{hist[BASE]} 个划分选了纯源刀迁移，"
              f"{hist.get('coral__none', 0)} 个选了仅 CORAL，后者出现在 {picked}。"
              f"源刀互验时，按阶段微调的选型得分在 {(source_delta > 1e-10).sum()} 个划分高于纯迁移，"
              f"{(source_delta.abs() <= 1e-10).sum()} 个持平，{(source_delta < -1e-10).sum()} 个较低。"
              "源刀互验每次只观察 24、48 或 96 个阶段均衡的验证文件，真实目标池包含 928 个自然分布的文件。", "",
              "## 各测试刀与训练预算", "",
              "| 测试刀 | 纯源刀迁移 | 源刀选择适应方式 | 固定按阶段微调 | 微调纠正 / 新增误判 | 早→中次数（迁移→微调） | 中→早次数（迁移→微调） |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for tool in (4, 5, 6):
        before, selected, after = (by_tool.loc[(a, tool)] for a in (BASE, PRIMARY, LOCAL))
        lines.append(f"| T{tool} | {fmt(before)} | {fmt(selected)} | {fmt(after)} | {int(after.gained)} / {int(after.lost)} | "
                     f"{int(before.n_01)} → {int(after.n_01)} | {int(before.n_10)} → {int(after.n_10)} |")
    lines += ["", "| 有标签训练文件 | 纯源刀迁移 | 源刀选择适应方式 | 固定按阶段微调 |",
              "|---:|---:|---:|---:|"]
    for budget in (48, 96, 192):
        lines.append(f"| {budget} | " + " | ".join(fmt(by_budget.loc[(a, budget)]) for a in (BASE, PRIMARY, LOCAL)) + " |")
    lines += ["", "| 对比纯源刀迁移 | 准确率升 / 平 / 降 | Macro-F1 升 / 平 / 降 | 纠正 / 新增 / 错到另一类 |",
              "|---|---:|---:|---:|"]
    for a, name in [(PRIMARY, "源刀选择适应方式"), (LOCAL, "固定按阶段微调"), (SELF, "微调并自训练"), ("coral__pseudo", "CORAL、微调并自训练")]:
        row = overall.loc[a]
        nums = " / ".join(str(int(row[c])) for c in CHANGES)
        lines.append(f"| {name} | {rises(scores,a,'accuracy')} | {rises(scores,a,'macro_f1')} | {nums} |")
    lines += ["", "## 全局对齐与阶段微调的差异", "",
              f"三个阶段在源刀抽样中各占三分之一。目标池按实际加工文件组成，三刀去重后早、中、晚期分别有 "
              f"{labels[0]}、{labels[1]}、{labels[2]} 个文件，中期占 {100*labels[1]/labels.sum():.2f}%。"
              f"全局 CORAL 后，中期误判早期由 {int(base.n_10):,} 次增至 {int(overall.loc['coral__none','n_10']):,} 次。"
              "整体特征中心与协方差会随阶段比例改变，这与整体对齐的误判方向相符。阶段构成与刀具差异的各自影响仍待独立实验分离。", "",
              f"固定按阶段微调使中期误判早期由 {int(base.n_10)} 次降至 {int(local.n_10)} 次，"
              f"早期误判中期由 {int(base.n_01)} 次变为 {int(local.n_01)} 次。"
              f"该配置的主分支为 {fmt(branches.loc[(LOCAL,'means')])}%，Tucker 单分支为 "
              f"{fmt(branches.loc[(LOCAL,'tucker')])}%，融合为 {fmt(local)}%。"
              "三均值主分支在适应时也使用两分支共同筛选的目标样本，其单独输出只衡量最终融合这一步的贡献。", "",
              "各配置最后一轮选中的目标样本用封存的真实阶段做离线核验。按阶段微调组只用这些样本估计中心，自训练组还将其用于分类器训练。", "",
              "| 末轮配置 | 候选入选次数 | 预测阶段与真值一致 % | 预测早期的精确率 % | 预测中期的精确率 % | 预测晚期的精确率 % |",
              "|---|---:|---:|---:|---:|---:|"]
    for a in [LOCAL, SELF, "coral__pseudo"]:
        vals = audits[(audits.arm == a) & audits["last"]].sum(numeric_only=True)
        class_precision = [100*vals[f"correct_{c}"]/vals[f"pred_{c}"] for c in range(3)]
        alg, stage = a.split("__")
        name = ALIGN_NAMES[alg] + "，" + STAGE_NAMES[stage]
        lines.append(f"| {name} | {int(vals.assigned):,} | {100*vals.correct/vals.assigned:.2f} | "
                     + " | ".join(f"{n:.2f}" for n in class_precision) + " |")
    lines += ["", "以上核验与混淆计数按文件和划分配对累计。每个物理文件在九个预算与种子组合中重复出现，"
              "独立测试刀具共三把。固定按阶段微调是九个预设方案在本轮 M2 上的比较结果。"
              "若依据这张表选定它用于后续研究，泛化增益仍需用独立刀具检验。"
              "当前适应结果适用于预先取得一整批无标签目标信号的场景，实时逐文件识别需要单独验证。",
              "", "[训练入口](run_adaptation.py) · [适应实现](m2_adaptation.py) · [评分入口](report_adaptation.py) · "
              "[实验协议](protocol.json) · [源刀选择锁定](源刀选择锁定.json) · [源刀验证得分](源刀选型.csv)",
              "", "[总体指标](总体指标.csv) · [逐刀指标](逐刀指标.csv) · [分预算指标](分预算指标.csv) · "
              "[逐划分指标](逐划分指标.csv) · [分支指标](分支指标.csv) · [伪标签核验](伪标签离线核验.csv) · [逐文件预测](逐文件预测.csv.gz)",
              "", "[Data1 原适应设置](../../跨工况基线_Data1/adaptation_matched_study.py) · "
              "[Data1 图传播与按类校正](../../跨工况基线_Data1/class_preserving_adaptation.py) · "
              "[M2 上轮 Tucker 对照](../Tucker真实样本对照/M2真实样本Tucker分支结果.md)", ""]
    (HERE / "M2跨刀迁移与域适应结果.md").write_text("\n".join(lines), encoding="utf-8")
    print(overall[["accuracy", "macro_f1", *CHANGES]].round(4).to_string())


if __name__ == "__main__":
    render()
