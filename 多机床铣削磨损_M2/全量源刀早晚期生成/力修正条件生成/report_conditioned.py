# -*- coding: utf-8 -*-
"""Score completed fold archives, with paired interventions and equal tool weights."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_conditioned import HERE, OUT, SETTINGS, old, read
from report_results import metrics, table
from replay_original_force import replay


NAMES = dict(real="仅真实数据", interp="纯插值", single="原单阶段 GAN", two="原两阶段 GAN",
             new_single="新版匹配单阶段 GAN", new_two="新版条件两阶段 GAN",
             exchange="新版同阶段交换修正", cut="新版切断力修正",
             old_force="原单阶段三均值＋新版核心", old_core="新版三均值＋原单阶段核心")
MAIN = ("real","interp","single","two","new_single","new_two")
METRICS = ["accuracy","macro_f1","main_accuracy","main_macro_f1","core_accuracy","core_macro_f1",
           "recall_early","recall_middle","recall_late","early_to_middle","middle_to_early","late_to_middle","middle_to_late"]
CHANGE = ["changed","corrected","harmed","main_changed","core_changed"]


def collect():
    truth = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    rows, contrasts, diagnostics, reference, predictions, checks = [],[],[],[],[],[]
    signature = read(OUT/"protocol.json")["signature"]
    for held in (4,5,6):
        info = read(OUT/f"T{held}.json")
        path = OUT/f"T{held}.npz"
        assert info["signature"] == signature and old.base.digest(path) == info["sha256"]
        diagnostics.extend(dict(tool=held,**log) for log in info["logs"])
        reference.extend(dict(tool=held,**row) for row in info["reference_test"])
        checks.append({k:info[k] for k in ("held","sources","source_counts","generated_counts","fusion_weight",
                                            "max_sample_error","max_score_error")})
        with np.load(path) as saved:
            test = truth.iloc[saved["te"]]
            assert test.tool.eq(held).all() and test.file.is_unique and len(test)==928
            y = test.stage_code.to_numpy(int)
            for policy, mode in SETTINGS:
                group = dict(tool=held,policy=policy,mode=mode)
                prefix = f"s_{policy}_{mode}_"
                for seed in old.SEEDS:
                    predicted, values = {}, {}
                    for arm in NAMES:
                        key = 0 if arm in ("real","interp") else seed
                        if arm in ("old_force","old_core"):
                            orig = saved[prefix+f"single_{key}"]
                            new = saved[prefix+f"new_two_{key}"]
                            m, c = (orig[0],new[1]) if arm=="old_force" else (new[0],orig[1])
                        else:
                            m,c = saved[prefix+f"{arm}_{key}"]
                        main,core = m.argmax(1),c.argmax(1)
                        p = old.archive.previous.combine(m,c,info["fusion_weight"]).argmax(1)
                        result = metrics(y,p)
                        for label, head in (("main",main),("core",core)):
                            scored = metrics(y,head)
                            for name in ("accuracy","macro_f1"):
                                result[f"{label}_{name}"] = scored[name]
                        if arm not in ("real","interp") or seed == old.SEEDS[0]:
                            rows.append(dict(**group,seed=key,arm=arm,**result))
                        predicted[arm] = (p,main,core)
                        values[arm] = result
                    p, m, c = predicted["new_two"]
                    for arm,(b,bm,bc) in predicted.items():
                        if arm=="new_two":
                            continue
                        corrected = int(((b!=y)&(p==y)).sum())
                        harmed = int(((b==y)&(p!=y)).sum())
                        effect = {k:values["new_two"][k]-values[arm][k] for k in METRICS}
                        np.testing.assert_allclose(effect["accuracy"],100*(corrected-harmed)/len(y),atol=1e-11)
                        contrasts.append(dict(**group,seed=seed,control=arm,**effect,changed=int((p!=b).sum()),
                                              corrected=corrected,harmed=harmed,main_changed=int((m!=bm).sum()),
                                              core_changed=int((c!=bc).sum())))
                    if (policy,mode)==("natural","uda"):
                        report = test[["signal_row","file","stage_code"]].copy()
                        report["tool"],report["seed"] = held,seed
                        for arm,(p,_,_) in predicted.items():
                            report[arm] = p
                        predictions.append(report)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/"主试验逐文件判决.csv.gz",index=False,encoding="utf-8-sig")
    old.write_json(OUT/"复算核验.json",checks)
    return tuple(pd.DataFrame(v) for v in (rows,contrasts,diagnostics,reference))


def original_force_results():
    truth = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    records, comparisons, diagnostic = [], [], []
    for held in (4,5,6):
        with threadpool_limits(limits=1):
            diagnostic.extend(replay(held))
        w = read(OUT/f"T{held}.json")["fusion_weight"]
        with np.load(OUT/f"T{held}.npz") as main, np.load(OUT/f"T{held}_fixed_force.npz") as extra:
            y = truth.iloc[main["te"]].stage_code.to_numpy(int)
            for seed in old.SEEDS:
                scores = {"original":main[f"s_natural_uda_two_{seed}"]}
                scores.update({a:extra[f"s_{a}_{seed}"] for a in ("aligned","swapped","cut")})
                predictions = {}
                for arm,(m,c) in scores.items():
                    p = old.archive.previous.combine(m,c,w).argmax(1)
                    predictions[arm] = p
                    records.append(dict(tool=held,seed=seed,arm=arm,**metrics(y,p),
                                        core_macro_f1=metrics(y,c.argmax(1))["macro_f1"]))
                a = predictions["aligned"]
                for arm,b in predictions.items():
                    comparisons.append(dict(tool=held,seed=seed,control=arm,changed=int((a!=b).sum()),
                                            corrected=int(((a==y)&(b!=y)).sum()),harmed=int(((a!=y)&(b==y)).sum())))
    frame = pd.DataFrame(records)
    diff = pd.DataFrame(comparisons)
    pd.DataFrame(diagnostic).to_csv(OUT/"固定原三均值生成诊断.csv",index=False,encoding="utf-8-sig")
    frame.to_csv(OUT/"固定原三均值逐刀逐种子.csv",index=False,encoding="utf-8-sig")
    diff.to_csv(OUT/"固定原三均值配对差值.csv",index=False,encoding="utf-8-sig")
    return frame.groupby(["arm","tool"]).mean(numeric_only=True).groupby("arm").mean(),diff


def main():
    rows,delta,logs,ref = collect()
    fold = rows.groupby(["policy","mode","arm","tool"])[METRICS].mean().reset_index()
    overall = fold.groupby(["policy","mode","arm"])[METRICS].mean().reset_index()
    for name,data in (("逐刀逐种子指标",rows),("逐刀指标",fold),("总体指标",overall),("两阶段逐刀逐种子配对差值",delta),
                      ("生成条件诊断",logs),("源刀实测力与核心方向核验",ref)):
        data.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    runs = delta.query("policy=='natural' and mode=='uda'")
    primary = overall.query("policy=='natural' and mode=='uda'").set_index("arm")
    best = primary.loc["new_two",["accuracy","macro_f1"]]
    paired = runs.groupby("control")[METRICS].mean()
    counts = runs.groupby("control")[CHANGE].sum()
    diag = logs.groupby("arm").mean(numeric_only=True)
    assembled = paired.join(counts)
    labels = dict(accuracy="准确率 %",macro_f1="Macro-F1 %",core_accuracy="辅助准确率 %",core_macro_f1="辅助 Macro-F1 %")
    lines = ["# M2 三向力修正与 Tucker 核心的条件生成实验",
             f"主试验中，新版两阶段得到 {best.accuracy:.4f}% 准确率和 {best.macro_f1:.4f}% Macro-F1。"
             f"相对纯插值的差值是 {paired.loc['interp','accuracy']:+.4f} 和 {paired.loc['interp','macro_f1']:+.4f} 个百分点，"
             f"相对原单阶段是 {paired.loc['single','accuracy']:+.4f} 和 {paired.loc['single','macro_f1']:+.4f} 个百分点，"
             f"相对新版匹配单阶段是 {paired.loc['new_single','accuracy']:+.4f} 和 {paired.loc['new_single','macro_f1']:+.4f} 个百分点。",
             "## 实验口径",
             "M2/T4、T5、T6 逐刀留出，每折 1,856 个真实训练文件、928 个测试文件。每个文件一个 4,096 点稳定切削片段，三均值与 3×66×8 波动张量分别经过源刀标准化、原秩 Tucker 投影。全量源文件进入分类训练。早期和晚期分别增补本阶段真实文件数的 50%，向上取整。中期用于真实训练和加工背景估计。",
             "主试验使用原自然文件权重和固定的批量无监督域适应，两把源刀确定的辅助融合权重按留出刀为 0、0.05、0.20。三个生成种子为 42、2026、3407。纯插值、旧版单阶段和旧版两阶段均重新运行，核对上一轮的样本、分数、匹配端点、实测参照、系数、各类权重及域平移。目标匿名特征仅参与原域适应。测试标签在评分脚本中使用。先按种子再按三把刀等权平均，种子重复使用相同测试文件。",
             "## 修改和机制核验",
             "原核心网络可直接读取完整插值特征、背景及与力头共享的噪声，另外接收锚点力加修正后的绝对值。力修正有界，目标主要约束分布矩、对抗分数及偏离插值的程度。每个样本得到什么力修正缺少逐样本约束。",
             "新版在原损失上增加权重为 1 的逐样本 Huber 力修正损失。目标是相近工况的实测参考力减去插值力，按该阶段原修正上限归一并裁到 [−1,1]。对第二阶段，取同一对端点扣除各自加工背景后的力差和核心差，分别按原上限归一。将本条实际力修正投影到端点力差方向，计算带岭项 1 的插值系数增量，并将新系数限制在 [0,1]。用这个位移乘端点核心差，经过 tanh 得到有界的条件修正。它与自由网络的修正各占可用幅度的一半。端点力差为零时，条件修正为零。",
             "新版匹配单阶段共享相同模型参数量、端点、逐样本监督、计算路线和更新预算，核心的投影输入取同一噪声的前三维经 tanh 后的值。串联组使用自己第一阶段输出的真实修正。每个 GAN 的生成器有 11,313 个可训练参数，两个判别器共 8,082 个，每次 180 次生成器更新和 360 次判别器更新，每批早晚各 16 条。配置在各留出刀评分前固定。",
             "在同一网络权重、端点和噪声上，同阶段滚动交换实际力修正，仅改变进入核心的条件。切断试验将此条件置零。两者都逐样本保留主 SVM 的三均值，并重新训练辅助 SVM。表中数值为各折与种子等权的标准化特征 RMS。饱和率表示绝对修正超过对应上限 95% 的坐标比例。",
             table(diag.loc[["two","new_two"]].rename(index=NAMES),"模型",
                   dict(force_rms="力修正",exchanged_force_rms="交换后力条件变化",core_rms="核心修正",
                        exchanged_core_rms="交换后核心变化",cut_core_rms="切断后核心变化",force_saturated="力饱和率"),6).replace("nan","—"),
             "源刀几何核验将第三条实测参考文件自己的力修正代入端点投影，比较投影得到的核心与其真实核心。这里仅评估显式条件项，先在同一早期或晚期内对三个留出刀折等权。参考文件来自源域，也可参与 GAN 训练。",
             table(ref.groupby("stage").mean(numeric_only=True).rename(index={0:"早期",2:"晚期"}),"参考阶段",
                   dict(anchor_rmse="插值核心误差",aligned_rmse="使用本条参考力",exchanged_rmse="使用交换的参考力"),6),
             "## 主试验结果",
             table(primary.loc[list(MAIN)].rename(index=NAMES),"方法",labels,4),
             "下表保留同一新版模型的三均值，观察核心条件的作用。最后两行将新旧模型的一个分类分支互换，两个 SVM 单独拟合，可以直接重组其保存的分数。",
             table(primary.loc[["new_two","exchange","cut","old_force","old_core"]].rename(index=NAMES),"方法",labels,4),
             "新版两阶段减去各对照。前两列为百分点，判决计数合计三把刀和三个生成种子，重复评分的同一文件会重复计数。",
             table(assembled.loc[["interp","single","new_single","exchange","cut","old_force","old_core"]].rename(index=NAMES),
                   "配对对照",dict(accuracy="准确率差",macro_f1="Macro-F1 差",changed="融合改判次数",corrected="纠正次数",harmed="新增误判次数",core_changed="辅助改判次数"),4)]
    primary_fold = fold.query("policy=='natural' and mode=='uda'")
    for control in ("interp","single","new_single"):
        detail = runs[runs.control==control]
        seed = detail.groupby("seed")[["accuracy","macro_f1"]].mean()
        lines += [f"相对{NAMES[control]}的逐种子差值，三把刀等权。",
                  table(seed,"种子",dict(accuracy="准确率差",macro_f1="Macro-F1 差"),4)]
    detail = primary_fold[primary_fold.arm.isin(("interp","single","new_single","new_two"))].copy()
    detail["label"] = "T"+detail.tool.astype(str)+" "+detail.arm.map(NAMES)
    lines += ["## 逐刀结果",table(detail.sort_values(["tool","arm"]).set_index("label"),"留出刀与方法",
              dict(accuracy="准确率 %",macro_f1="Macro-F1 %",early_to_middle="早→中",middle_to_early="中→早",
                   late_to_middle="晚→中",middle_to_late="中→晚"),3),"## 读出设置敏感性"]
    for policy,mode in SETTINGS[1:]:
        name = {"natural":"每文件等权","balanced":"刀具×阶段等权"}[policy]+{"uda":"、批量域适应","source":"、源刀直接迁移"}[mode]
        frame = overall[(overall.policy==policy)&(overall["mode"]==mode)].set_index("arm")
        lines.extend([name,table(frame.loc[list(MAIN)].rename(index=NAMES),"方法",dict(accuracy="准确率 %",macro_f1="Macro-F1 %"),4)])
    fixed,diff = original_force_results()
    names = dict(original="旧版原配核心",aligned="新版核心接收本条旧版三均值",swapped="新版核心接收交换的旧版修正",cut="新版核心切断旧版修正")
    same = diff[diff.control=="original"][["changed","corrected","harmed"]].sum()
    lines += ["## 固定旧版生成三向平均力的补充归因",
              "主试验完成后，对同一个新版第二阶段追加一次推理干预。固定自由网络的输出、端点及噪声，给显式条件通路传入旧版两阶段生成的三均值，再把同一组三均值交给主 SVM。每个种子的主 SVM 分数都与旧版逐文件完全一致。新版第二阶段在训练期间见到的是新版力修正，旧版力修正的幅度分布有所不同。重新拟合辅助 SVM，沿用主试验融合设置。",
              table(fixed.loc[list(names)].rename(index=names),"固定第一阶段的方式",dict(accuracy="准确率 %",macro_f1="Macro-F1 %",core_macro_f1="辅助 Macro-F1 %"),4),
              f"使用本条旧版三均值的新版核心相对原配核心，三折三个种子合计翻转 {int(same.changed)} 次最终判决，纠正 {int(same.corrected)} 次，新增 {int(same.harmed)} 次误判。固定旧版主分支后，本条力修正与阶段内交换的力修正之间共有 {int(diff.loc[diff.control=='swapped','changed'].sum())} 次最终判决差异。",
              "## 本轮能够支持的结论",
              f"旧模型中有 {100*diag.loc['two','force_saturated']:.2f}% 的力修正坐标逼近其上限。新版将力修正联系到端点间实测的核心差异，在源域早期、晚期都能降低参考核心重建误差。然而，给新版辅助分支改用同阶段另一条样本的力修正，三把刀三个种子一共只改变 {int(counts.loc['exchange','changed'])} 次融合判决。使用本条修正相对交换修正纠正了 {int(counts.loc['exchange','corrected'])} 次，新增 {int(counts.loc['exchange','harmed'])} 次误判。",
              f"完整新版的主 SVM 单独识别时，Macro-F1 从原两阶段的 {primary.loc['two','main_macro_f1']:.2f}% 变为 {primary.loc['new_two','main_macro_f1']:.2f}%。换回旧版力后，即使保留新版第二阶段，融合 Macro-F1 也回到 {fixed.loc['aligned','macro_f1']:.2f}%。本轮总分下降主要随主分支变化。三把留出刀上的结果支持新版核心确实读取了力条件，未观察到这条连接带来一致的分类增益。",
              "## 复现与输出","运行 `python -B run_conditioned.py --workers 3`，随后运行 `python -B report_conditioned.py`。"
              "results 文件夹保存每折合成特征、两分支逐文件分数、逐种子指标、配对差值和干预诊断。独立的留出单位共三把刀。"]
    (HERE/"M2力修正条件生成实验结果.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(primary.loc[list(NAMES),["accuracy","macro_f1","main_macro_f1","core_macro_f1"]].to_string())
    print(diag[["force_rms","exchanged_force_rms","core_rms","exchanged_core_rms","force_saturated"]].to_string())
    print(assembled.loc[["interp","single","new_single","exchange","cut"],["accuracy","macro_f1",*CHANGE]].to_string())
    print(fixed[["accuracy","macro_f1","core_macro_f1"]].to_string())


if __name__ == "__main__":
    main()
