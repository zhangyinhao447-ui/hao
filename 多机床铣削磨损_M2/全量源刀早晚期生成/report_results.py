# -*- coding: utf-8 -*-
"""Score saved blind predictions, check the historical baseline, and write paired comparisons."""
import gzip
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from run_experiment import HERE, OUT, PACKED, POLICIES, ARMS, SEEDS, ADAPTATION, archive, base

FIXED = {"real", "repeat", "interp", "interp_linear"}
NAMES = dict(real="全部真实", repeat="重复早晚实测", interp="非线性配对插值", single="非线性单阶段 GAN",
             two="非线性两阶段 GAN", interp_linear="直线配对插值", two_linear="直线两阶段 GAN",
             two_linear_fixed="固定非线性端点，仅换直线条件", two_noadv="两阶段去生成器对抗项（补充）")
REGIMES = dict(source="源刀直接迁移", uda="固定批量域适应")
SCORES = ["accuracy", "macro_f1", "recall_early", "precision_early", "recall_late", "precision_late",
          "recall_middle", "balanced_accuracy", "main_accuracy", "main_macro_f1", "core_accuracy", "core_macro_f1"]
COUNTS = ["early_to_middle", "middle_to_early", "late_to_middle", "middle_to_late"]


def metrics(y, pred):
    matrix = np.bincount(3*y+pred, minlength=9).reshape(3, 3)
    total, assigned, hits = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    recall = hits / total
    precision = np.divide(hits, assigned, out=np.zeros(3), where=assigned > 0)
    macro = (2*hits/(total+assigned)).mean()
    np.testing.assert_allclose(macro, f1_score(y, pred, average="macro", labels=[0,1,2], zero_division=0))
    return dict(accuracy=100*hits.sum()/len(y), macro_f1=100*macro, balanced_accuracy=100*recall.mean(),
                recall_early=100*recall[0], precision_early=100*precision[0], recall_middle=100*recall[1],
                recall_late=100*recall[2], precision_late=100*precision[2], early_to_middle=matrix[0,1],
                middle_to_early=matrix[1,0], late_to_middle=matrix[2,1], middle_to_late=matrix[1,2])


def verify_case(arr, info, meta, historical, signature, basis, held):
    assert info["signature"] == signature and info["test_tool"] == held and info["representation"] == basis
    tr, te = arr["tr"], arr["te"]
    assert len(np.unique(tr)) == 1856 and len(np.unique(te)) == 928 and not np.intersect1d(tr, te).size
    np.testing.assert_array_equal(te, np.flatnonzero(meta.tool == held))
    np.testing.assert_array_equal(tr, np.flatnonzero(meta.tool != held))
    np.testing.assert_array_equal(arr["source_y"], meta.stage_code.iloc[tr])
    counts = np.bincount(arr["source_y"], minlength=3)
    expected = (counts + 1) // 2
    expected[1] = 0
    np.testing.assert_array_equal(np.bincount(arr["fake_y"], minlength=3), expected)
    assert np.all(arr["fraction"] >= .2) and np.all(arr["fraction"] <= .8)
    for prior in ("nonlinear", "linear"):
        refs, left, right = arr["ids_"+prior].T
        assert np.isin(np.r_[refs,left,right], tr).all()
        assert np.all((refs != left) & (refs != right))
        assert np.all(meta.tool.to_numpy()[left] != meta.tool.to_numpy()[right])
        for idx in (refs, left, right):
            np.testing.assert_array_equal(meta.stage_code.to_numpy()[idx], arr["fake_y"])
    np.testing.assert_array_equal(arr["ids_nonlinear"][:,0], arr["ids_linear"][:,0])
    for arm in ARMS:
        for seed in ((0,) if arm in FIXED else SEEDS):
            extra = arr[f"x_{arm}_{seed}"]
            assert len(extra) == (0 if arm == "real" else expected.sum()) and np.isfinite(extra).all()
    for policy in POLICIES[basis]:
        mass = arr["fake_weights_"+policy]
        original = arr["cell_weights"] if policy == "balanced" else np.ones(len(tr))
        for s in (0,2):
            np.testing.assert_allclose(mass[arr["fake_y"] == s], original[arr["source_y"] == s].mean())
    if basis != "archive65":
        return None
    m, c = arr["s_balanced_source_real_0"]
    fused = archive.previous.combine(m, c, info["fusion_weight"])
    error = 0.
    h = historical.loc[te]
    np.testing.assert_array_equal(h.file.to_numpy(), meta.iloc[te].file.to_numpy())
    for name, v in (("main",m), ("core",c), ("fusion",fused)):
        np.testing.assert_array_equal(v.argmax(axis=1), h[name+"_pred"])
        original = h[[f"{name}_score_{i}" for i in range(3)]].to_numpy()
        error = max(error, float(np.abs(v-original).max()))
    assert error < 2e-5, error
    return error


def collect():
    meta = pd.read_csv(PACKED / "per_tool_wear_stage_labels.csv")
    historical = pd.read_csv(archive.OUT / "predictions.csv").set_index("signal_row")
    sig = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["signature"]
    rows, differences, all_logs, shifts, audit = [], [], [], [], []
    file_path = OUT / "逐文件预测.csv.gz"
    tmp = file_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8-sig", newline="") as stream:
        first = True
        for basis, policies in POLICIES.items():
            for held in (4,5,6):
                tag = OUT / f"T{held}_{basis}"
                info = json.loads(tag.with_suffix(".json").read_text(encoding="utf-8"))
                assert base.digest(tag.with_suffix(".npz")) == info["arrays_sha256"]
                weight = info["fusion_weight"]
                all_logs.extend(dict(basis=basis, tool=held, **v) for v in info["training"])
                for policy, rounds in info["target_shift"].items():
                    shifts.extend(dict(basis=basis, tool=held, weights=policy, **v) for v in rounds)
                with np.load(tag.with_suffix(".npz")) as arr:
                    error = verify_case(arr, info, meta, historical, sig, basis, held)
                    audit.append(dict(tool=held, basis=basis, real=info["source_counts"],
                                      added=info["synthetic_counts"], eligible=info["eligible_refs"],
                                      historical_max_score_error=error))
                    target = meta.iloc[arr["te"]]
                    y = target.stage_code.to_numpy(int)
                    for policy in policies:
                        for regime in ADAPTATION:
                            group = dict(basis=basis, weights=policy, regime=regime, tool=held)
                            predictions, measures = {}, {}
                            for arm in ARMS:
                                for seed in ((0,) if arm in FIXED else SEEDS):
                                    m, c = arr[f"s_{policy}_{regime}_{arm}_{seed}"]
                                    assert m.shape == c.shape == (928,3) and np.isfinite([m,c]).all()
                                    pred = archive.previous.combine(m, c, weight).argmax(1)
                                    main, core = m.argmax(1), c.argmax(1)
                                    result = metrics(y, pred)
                                    for name, p in (("main",main),("core",core)):
                                        result[name+"_accuracy"] = 100*np.mean(y == p)
                                        result[name+"_macro_f1"] = 100*f1_score(y, p, average="macro")
                                    rows.append(dict(**group, arm=arm, seed=seed, **result))
                                    predictions[arm,seed], measures[arm,seed] = pred, result
                                    report = target[["signal_row","file","stage_code"]].assign(**group, arm=arm,
                                                       seed=seed, main=main, tucker=core, fused=pred)
                                    report.to_csv(stream, index=False, header=first)
                                    first = False
                            for arm in ARMS:
                                controls = ["real"] if arm != "real" else []
                                if arm == "two":
                                    controls += ["repeat","interp","single","two_linear","two_linear_fixed","two_noadv"]
                                if arm == "single":
                                    controls += ["interp"]
                                if arm == "two_linear":
                                    controls += ["interp_linear"]
                                for control in controls:
                                    runs = (0,) if arm in FIXED and control in FIXED else SEEDS
                                    for seed in runs:
                                        ka, kb = (arm,0 if arm in FIXED else seed), (control,0 if control in FIXED else seed)
                                        a, b = predictions[ka], predictions[kb]
                                        better = int(np.sum((b != y) & (a == y)))
                                        worse = int(np.sum((b == y) & (a != y)))
                                        delta = {k:measures[ka][k]-measures[kb][k] for k in SCORES+COUNTS}
                                        np.testing.assert_allclose(delta["accuracy"], 100*(better-worse)/len(y), atol=1e-11)
                                        differences.append(dict(**group, arm=arm, control=control, seed=seed, **delta,
                                                                changed=int(np.sum(a!=b)), corrected=better, harmed=worse))
    tmp.replace(file_path)
    return pd.DataFrame(rows), pd.DataFrame(differences), pd.DataFrame(all_logs), pd.DataFrame(shifts), audit


def table(frame, index, columns, digits=3):
    lines = ["| " + " | ".join([index]+list(columns.values())) + " |",
             "|"+"|".join(["---"]+["---:"]*len(columns))+"|"]
    for label, row in frame.iterrows():
        cells = [f"{row[key]:.{digits}f}" for key in columns]
        lines.append("| "+" | ".join([str(label)]+cells)+" |")
    return "\n".join(lines)


def write_report(data, diff, logs, shifts, audit):
    group = ["basis","weights","regime","arm"]
    tool = data.groupby(group+["tool"])[SCORES+COUNTS].mean().reset_index()
    overall = tool.groupby(group)[SCORES+COUNTS].mean().reset_index()
    for name, frame in (("逐种子指标",data),("逐刀指标",tool),("总体指标",overall),("逐刀逐种子配对",diff),
                        ("生成器诊断",logs),("匿名目标域适应记录",shifts)):
        frame.to_csv(OUT/(name+".csv"), index=False, encoding="utf-8-sig")
    pooled = diff.groupby(group+["control","tool"])[SCORES+COUNTS+["changed","corrected","harmed"]].mean()
    effects = pooled.groupby(group+["control"]).mean().reset_index()
    effects.to_csv(OUT/"等权配对差值.csv",index=False,encoding="utf-8-sig")
    (OUT/"核验.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    primary = overall.query("basis=='wear66' and weights=='natural'")
    uda = primary[primary.regime=="uda"].set_index("arm")
    vs_interp = uda.loc["two", SCORES] - uda.loc["interp", SCORES]
    vs_noadv = uda.loc["two", SCORES] - uda.loc["two_noadv", SCORES]
    paired = diff.query("basis=='wear66' and weights=='natural' and arm=='two'")
    seed_diff = (paired[paired.control=="interp"]
                 .groupby(["regime","seed"])[["accuracy","macro_f1"]].mean().reset_index())
    changed = int(paired.loc[paired.control=="single","changed"].sum())
    uda_wins = int((seed_diff.loc[seed_diff.regime=="uda","accuracy"] > 0).sum())
    weighted = overall.query("basis=='wear66' and weights=='balanced' and regime=='uda'").set_index("arm")
    lines = ["# M2 全量源刀、只增强早晚期的跨刀实验",
             "## 本轮结果",
             f"全量文件等权且使用域适应时，非线性两阶段 GAN 的准确率为 {uda.loc['two','accuracy']:.2f}%，Macro-F1 为 {uda.loc['two','macro_f1']:.2f}%。"
             f"它比非线性配对纯插值高 {vs_interp['accuracy']:.2f} 和 {vs_interp['macro_f1']:.2f} 个百分点。三个生成种子中有 {uda_wins} 个在准确率上超过插值。",
             f"自然权重下，源刀直接迁移和域适应中，单阶段与两阶段产生不同最终判决的文件次数合计为 {changed}。"
             f"补充消融中，保留生成器的对抗项比去掉该项平均高出 {vs_noadv['accuracy']:.2f} 个准确率百分点和 {vs_noadv['macro_f1']:.2f} 个 Macro-F1 百分点（域适应）。",
             f"仅把 SVM 换回原刀具×阶段权重，保持 3×66 张量、生成样本和域适应算法后，纯插值为 {weighted.loc['interp','accuracy']:.2f}% / {weighted.loc['interp','macro_f1']:.2f}%，"
             f"非线性两阶段 GAN 为 {weighted.loc['two','accuracy']:.2f}% / {weighted.loc['two','macro_f1']:.2f}%。两阶段相对插值的排序随训练权重改变。",
             "## 数据与训练设置",
             "每折使用两把完整源刀的 1,856 个不同文件，用整把第三刀的 928 个真实文件评分。三个 GAN 种子为 42、2026、3407，插值端点、数量和权重在种子间固定。先在同一把刀内平均生成初始化，再对三把刀等权。没有重新抽取真实训练文件。",
             "主试验使用去整段均值的 3×66×8 波动张量、完全均衡 Tucker，以及每个真实文件在 SVM 中权重为 1 的读出。同一组内所有方法共享只在源刀确定的秩、标准化、两个 SVM 的 C 和核宽度及融合权重。T4、T5、T6 的辅助融合权重分别为 0、0.05、0.20。模型输入特征为力和波动，源刀 VB 和接触时间只约束生成。",
             "## 全量归档复现",
             "按原 3×65×8 张量和刀具×阶段权重复现了三均值、Tucker 和融合的所有逐文件判决。"
             +f"最大类别分数绝对差为 {max(v['historical_max_score_error'] or 0. for v in audit):.3g}。另在 3×66×8 基础上保留同种 SVM 权重作敏感性对照。",
             "## 训练与对照",
             "每把源刀独立拟合 VB 对累计接触时间的两转折分段线性曲线，另拟合一条全寿命直线。源刀内部同阶段按工况相近、拟合 VB 和局部速率相近匹配两个不同源刀端点和一个独立的实测参考文件。加工背景由两把源刀的真实中期近邻等权估计。插值先混合同阶段端点的背景残差，再加回参考工况背景。原始公开 VB 含测点间插值，曲线表示发布标签的轨迹。",
             "每折早期和晚期各增加该阶段真实数的一半，向上取整，中期零增加。单个增强样本等权于该阶段平均真实样本。实测重复、纯插值、单阶段与两阶段使用相同位置与权重。"
             "两个 GAN 使用相同随机流、源刀实测参照、两个判别器、损失与步数。并行单阶段的局部头使用共享噪声的三维条件，串联两阶段的局部头接收第一阶段实际生成的三向力。均值和核心分别进入主 SVM 和辅助 SVM。",
             "在查看原定组的结果后增补两阶段去对抗项对照。此组只将生成器的对抗项系数设为零，保留源实测分布矩约束、偏离插值的惩罚、相同训练批次及判别器更新。原定组一起重跑校验。",
             "直线整体消融同时更换匹配规则中的磨损坐标和生成器的磨损条件，保持相同的参考文件、混合系数和数量。固定端点的直线消融则只替换训练与采样时的条件，仍使用非线性的配对。所有组共用原先的真实阶段标签。",
             "源刀直接迁移仅在推断时使用目标力信号。批量无监督域适应一次使用匿名目标信号，以真实源刀的主、辅和图传播共同选择目标样本，用固定两轮按阶段平移校正真实及合成训练样本。同一个权重方案下，各增强组共用完全相同的平移。目标 VB、寿命终点、加工顺序和标签均未传给适应器或 GAN。"]
    cnt = pd.DataFrame([dict(tool=f"T{v['tool']}",early=v["real"][0],middle=v["real"][1],late=v["real"][2],
                             extra_e=v["added"][0],extra_l=v["added"][2]) for v in audit if v["basis"]=="wear66"]).set_index("tool")
    lines.append(table(cnt, "留出刀", dict(early="源早",middle="源中",late="源晚",extra_e="增早",extra_l="增晚"), 0))
    columns = dict(accuracy="准确率 %",macro_f1="Macro-F1 %",recall_early="早期召回 %",precision_early="早期精确率 %",
                   recall_late="晚期召回 %",precision_late="晚期精确率 %")
    for regime, name in REGIMES.items():
        lines.append("## 自然分布全量训练 · "+name)
        frame = primary[primary.regime==regime].set_index("arm").loc[list(ARMS)].rename(index=NAMES)
        lines.append(table(frame, "方法", columns, 3))
        changes = effects.query("basis=='wear66' and weights=='natural' and regime==@regime and arm=='two'").set_index("control")
        lines.append("两阶段 GAN 减去同配置对照的差值，单位为百分点。")
        lines.append(table(changes.rename(index=NAMES), "对照", {k:v.replace(" %","") for k,v in columns.items()},4))
        lines.append("逐生成种子的两阶段 GAN 相对纯插值差值，三把刀等权，单位为百分点。")
        lines.append(table(seed_diff[seed_diff.regime==regime].set_index("seed"),
                           "生成种子", dict(accuracy="准确率",macro_f1="Macro-F1"),4))
        lines.append("逐刀误判次数先对该刀的三个生成种子取平均。")
        shown = tool.query("basis=='wear66' and weights=='natural' and regime==@regime").copy()
        shown = shown[shown.arm.isin(("real","interp","single","two"))]
        shown["row"] = "T"+shown.tool.astype(str)+" "+shown.arm.map(NAMES)
        lines.append(table(shown.sort_values(["tool","arm"]).set_index("row"), "刀具和方法",
                           dict(early_to_middle="早→中",middle_to_early="中→早",late_to_middle="晚→中",middle_to_late="中→晚"),2))
    lines += ["## 读出权重与原张量敏感性",
              "下表在每一种张量与 SVM 权重组合内部比较同一对照。原归档张量包括绝对 RMS，3×66 张量描述去均值后的波动。"]
    comparison = overall[overall.arm.isin(("real","interp","single","two"))].copy()
    comparison["row"] = comparison.basis+" / "+comparison.weights+" / "+comparison.regime+" / "+comparison.arm.map(NAMES)
    lines.append(table(comparison.set_index("row"),"张量 / SVM 权重 / 目标数据 / 方法",dict(accuracy="准确率 %",macro_f1="Macro-F1 %"),4))
    lines += ["## 生成诊断和解释范围",
              f"单阶段与两阶段生成器均为 {int(logs.generator_parameters.iloc[0]):,} 个可训练参数，两判别器合计 {int(logs.critic_parameters.iloc[0]):,} 个。每次拟合 180 次生成器更新和 360 次判别器更新。",
              "各列是标准化特征的均方根变化。打乱第一阶段时只在相同阶段内交换力修正量，固定端点、噪声和网络权重。它检验第二阶段是否读取该条件。"]
    diag = logs.query("basis=='wear66'").groupby("arm").mean(numeric_only=True).rename(index=NAMES)
    lines.append(table(diag,"模型",dict(mean_correction_rms="三均值离开插值",core_correction_rms="核心离开插值",
                                       shuffled_link_core_rms="打乱第一阶段后的核心变化"),6))
    lines += ["独立评估单位为三把刀。同一文件随不同 GAN 初始化重复评分，不作为新的独立实测。该比较对应一次预设的 50% 增强配额和既有源刀选参，不提供跨转速或实时域适应的验证。",
              "复现时从本目录运行 `python -B run_experiment.py --workers 3`，随后运行 `python -B report_results.py`。生成档案记录了源刀编号、匹配端点、均值与核心生成结果、平移量及每个分支的逐文件分数。"]
    (HERE/"M2全量早晚期生成实验结果.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(primary[["regime","arm","accuracy","macro_f1","recall_early","precision_early","recall_late","precision_late"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    write_report(*collect())
