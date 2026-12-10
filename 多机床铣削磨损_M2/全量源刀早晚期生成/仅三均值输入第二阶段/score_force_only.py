# -*- coding: utf-8 -*-
"""Offline paired scoring of the original M2 readout and 3-D force-only core decoders."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from run_force_only import HERE, OUT, SETTINGS, old, read, force_decoder
from report_results import metrics, table


NAMES = dict(real="仅真实数据", interp="纯插值", single="原单阶段 GAN", fixed_interp="固定原三均值＋插值核心",
             two="原两阶段 GAN", res3="三维力修正插值核心", direct3="三维力直接生成核心",
             res3_wide="等参数三维残差", direct3_wide="等参数三维直接生成")
NAMES.update({name+"_mu0": NAMES[name]+"（核心端改用插值力）" for name in force_decoder.ARMS})
MAIN = ("real","interp","single","fixed_interp","two","res3","direct3","res3_wide","direct3_wide")
MEASURES = ["accuracy","macro_f1","main_accuracy","main_macro_f1","core_accuracy","core_macro_f1",
            "core_em_auc","early_to_middle","middle_to_early","late_to_middle","middle_to_late","core_e_to_m"]


def spread(x):
    return force_decoder.rms(x-x.mean(axis=0))


def measure(scores, weight, y):
    m,c = scores
    p = old.archive.previous.combine(m,c,weight).argmax(1)
    pm,pc = m.argmax(1),c.argmax(1)
    result = metrics(y,p)
    for name,head in (("main",pm),("core",pc)):
        row = metrics(y,head)
        result[name+"_accuracy"] = row["accuracy"]
        result[name+"_macro_f1"] = row["macro_f1"]
        if name=="core":
            result["core_e_to_m"] = row["early_to_middle"]
    mask = y < 2
    result["core_em_auc"] = 100*roc_auc_score(y[mask]==0,c[mask,0]-c[mask,1])
    return result,p,pc


def collect():
    meta = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    signature = read(OUT/"protocol.json")["signature"]
    metrics_rows, contrasts, source_quality, target_quality = [],[],[],[]
    diagnostics, predictions, t5, audits = [],[],[],[]
    for held in (4,5,6):
        path = OUT/f"T{held}.npz"
        info = read(path.with_suffix(".json"))
        assert info["signature"]==signature and info["sha256"]==old.base.digest(path)
        audits.append({k:info[k] for k in ("held","sources","added","weight","legacy_replay_exact","all_main_scores_exact")})
        diagnostics.extend(dict(tool=held,**r) for r in info["diagnostics"])
        with np.load(path) as data,np.load(old.OUT/f"T{held}_wear66.npz") as prev:
            test = meta.iloc[data["te"]].reset_index(drop=True)
            assert len(test)==928 and test.tool.eq(held).all() and test.file.is_unique
            y = test.stage_code.to_numpy(int)
            fy = data["fake_y"]
            ref = data["source_reference_core"]
            true_core = data["measured_test_core"]
            for arm in ("interp","single",*force_decoder.ARMS):
                for seed in ((0,) if arm=="interp" else old.SEEDS):
                    fc = data[f"x_{arm}_{seed}"][:,3:]
                    for stage in old.gan.MINORITY:
                        mask = fy==stage
                        source_quality.append(dict(tool=held,arm=arm,seed=seed,stage=stage,
                                                   reference_rmse=force_decoder.rms(fc[mask]-ref[mask]),
                                                   spread_ratio=spread(fc[mask])/spread(ref[mask])))
            for arm in ("source_constant","direct3","direct3_wide"):
                for seed in ((0,) if arm=="source_constant" else old.SEEDS):
                    predicted = (np.broadcast_to(data["source_core_center"],true_core.shape)
                                 if arm=="source_constant" else data[f"reconstruct_{arm}_{seed}"])
                    for stage in old.gan.MINORITY:
                        mask=y==stage
                        target_quality.append(dict(tool=held,arm=arm,seed=seed,stage=stage,
                                                   measured_core_rmse=force_decoder.rms(predicted[mask]-true_core[mask])))
            for policy,mode in SETTINGS:
                prefix = f"s_{policy}_{mode}_"
                for seed in old.SEEDS:
                    group = dict(tool=held,policy=policy,mode=mode,seed=seed)
                    pred, core_pred, values, score_cache = {},{},{},{}
                    for name in NAMES:
                        idx = 0 if name in ("real","interp") else seed
                        store = prev if name=="real" else data
                        s = store[f"{prefix}{name}_{idx}"]
                        result,p,c = measure(s,info["weight"],y)
                        if idx!=0 or seed==old.SEEDS[0]:
                            metrics_rows.append(dict(**{**group,"seed":idx},arm=name,**result))
                        pred[name],core_pred[name],values[name],score_cache[name] = p,c,result,s
                    for arm in force_decoder.ARMS:
                        controls = [arm+"_mu0"]
                        if arm!="two":
                            controls.extend(["two","single","interp","fixed_interp"])
                        if arm=="direct3":
                            controls.append("res3")
                        if arm.endswith("_wide"):
                            controls.append(arm.removesuffix("_wide"))
                        for ctrl in controls:
                            p,b = pred[arm],pred[ctrl]
                            fixed,harmed = int(((p==y)&(b!=y)).sum()),int(((p!=y)&(b==y)).sum())
                            change = {k:values[arm][k]-values[ctrl][k] for k in MEASURES}
                            np.testing.assert_allclose(change["accuracy"],100*(fixed-harmed)/len(y),atol=1e-11)
                            contrasts.append(dict(**group,arm=arm,control=ctrl,**change,changed=int((p!=b).sum()),
                                                  corrected=fixed,harmed=harmed,core_changed=int((core_pred[arm]!=core_pred[ctrl]).sum()),
                                                  e_to_m_fixed=int(((y==0)&(b==1)&(p==0)).sum()),
                                                  e_to_m_added=int(((y==0)&(b==0)&(p==1)).sum())))
                    if (policy,mode)==("natural","uda"):
                        files=test[["signal_row","file","run","stage_code"]].copy()
                        files["tool"],files["seed"]=held,seed
                        for arm in NAMES:
                            files[arm]=pred[arm]
                            files["core_"+arm]=core_pred[arm]
                        predictions.append(files)
                        if held==5:
                            early=files[files.stage_code==0].copy()
                            assert len(early)==39
                            pos=early.index.to_numpy()
                            m=score_cache["two"][0]
                            early["required_aux_gap"]=((1-info["weight"])/info["weight"])*(m[pos,1]-m[pos,0])
                            for arm in ("two","res3","direct3","res3_wide","direct3_wide"):
                                cs=score_cache[arm][1]
                                early[arm+"_aux_gap"]=cs[pos,0]-cs[pos,1]
                            t5.append(early)
    old.write_json(OUT/"固定条件复算核验.json",audits)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/"主试验逐文件判决.csv.gz",index=False,encoding="utf-8-sig")
    return tuple(pd.DataFrame(r) for r in (metrics_rows,contrasts,source_quality,target_quality,diagnostics))+(pd.concat(t5,ignore_index=True),)


def averaged_quality(frame,metric):
    return frame.groupby(["arm","tool","stage"])[metric].mean().groupby(["arm","stage"]).mean().unstack()


def main():
    rows,delta,sq,tq,logs,t5=collect()
    keys=["policy","mode","arm"]
    fold=rows.groupby(keys+["tool"])[MEASURES].mean().reset_index()
    overall=fold.groupby(keys)[MEASURES].mean().reset_index()
    for name,frame in (("逐刀逐种子指标",rows),("逐刀指标",fold),("总体指标",overall),("配对变化",delta),
                       ("源刀核心匹配与离散度",sq),("留出刀实测力重建",tq),("条件干预诊断",logs),("T5逐早期文件核对",t5)):
        frame.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    primary=overall.query("policy=='natural' and mode=='uda'").set_index("arm")
    paired=delta.query("policy=='natural' and mode=='uda'")
    logs_by_arm=logs.groupby("arm").mean(numeric_only=True)
    err=averaged_quality(sq,"reference_rmse")
    ratios=averaged_quality(sq,"spread_ratio")
    qtable=pd.DataFrame(dict(early_error=err[0],late_error=err[2],early_ratio=ratios[0],late_ratio=ratios[2]))
    target=averaged_quality(tq,"measured_core_rmse").rename(columns={0:"early_error",2:"late_error"})
    target["avg"]=(target.early_error+target.late_error)/2
    names=NAMES.copy()
    names["source_constant"]="真实源刀核心常数预测"
    base=primary.loc["two"]
    residual=primary.loc["res3"]
    direct=primary.loc["direct3"]
    lines=["# M2 第二阶段只输入三向平均力的消融实验",
           f"原两阶段的融合准确率 / Macro-F1 为 {base.accuracy:.4f}% / {base.macro_f1:.4f}%。只删去核心网络的 81 维输入、保留插值核心时为 {residual.accuracy:.4f}% / {residual.macro_f1:.4f}%。严格由 3 维力直接生成 30 维核心时为 {direct.accuracy:.4f}% / {direct.macro_f1:.4f}%。",
           "## 输入和训练设置",
           "原版第二阶段的输入是插值对、工况与磨损条件、背景和噪声组成的 81 维 h，以及第一阶段生成的 3 维力。其输出为插值核心加上按阶段限幅的网络修正。第一项试验仅删除 h，通过三向力网络修正已有插值核心。第二项试验直接输出标准化 Tucker 核心，生成时该网络仅接收三向力，没有接入插值核心、阶段限幅或独立噪声。第一阶段仍使用原来的 h，严格三维指的是第二阶段接口。",
           "两项试验均沿用原 WGAN-GP 的均值与联合判别器、分阶段分布矩损失和偏离插值的损失。判别器条件及训练时计算损失使用的参照与原版相同。直接生成头的输出层是线性层。按原零权重输出层初始化，直接生成的起点为标准化零核心，残差组的起点为插值核心。原版与两种三维头均有 180 次生成器更新、360 次判别器更新，每批早、晚各 16 条。",
           "默认保留两层 40 单元隐藏层。三维网络共 3,030 个有效可训练参数，复制原输入层末三列与公共网络层的初值。容量对照预先使用 55、70 个隐藏单元，三维头与原版均为 6,270 个参数。每种宽度的残差和直接生成共享初始权重、所用样本和随机噪声流。",
           "重放种子 42、2026、3407 下原第一阶段每次训练和最终采样的力输出。原两阶段的样本和重新拟合两个 SVM 后的类别分数与历史档案逐值一致。全量两把源刀共 1,856 个文件，第三把真实测试刀 928 个文件。早晚各增 50%（向上取整），中期只用实测。两类合成核心均由本次相应的第二阶段输出。插值端点、生成数、样本权重、Tucker 基、两轮 UDA、SVM 及 T4/T5/T6 的辅助权重 0 / 0.05 / 0.20 固定。各新组在核对训练力的坐标后共用同种子原版的主分数，只重拟合辅助 SVM。评估先在刀内平均种子，再将三把刀等权。",
           "## 主试验",
           table(primary.loc[list(MAIN)].rename(index=NAMES),"方法",dict(accuracy="融合准确率 %",macro_f1="融合 Macro-F1 %",core_accuracy="辅助准确率 %",core_macro_f1="辅助 Macro-F1 %",core_em_auc="辅助早中 AUC %"),4)]
    contrasts=paired[(paired.arm.isin(("res3","direct3","res3_wide","direct3_wide")))&(paired.control=="two")]
    con=contrasts.groupby("arm")[["accuracy","macro_f1","core_macro_f1"]].mean().join(
        contrasts.groupby("arm")[["changed","corrected","harmed"]].sum())
    lines+=["相对原两阶段的配对差值，分数单位为百分点。判决合计三把刀、三个随机种子，同一真实文件会跨种子重复计数。",
            table(con.loc[["res3","direct3","res3_wide","direct3_wide"]].rename(index=NAMES),"比较组",
                  dict(accuracy="准确率差",macro_f1="Macro-F1 差",core_macro_f1="辅助 Macro-F1 差",changed="改判次数",corrected="纠正次数",harmed="新增误判次数"),4),
            "## 核心对第一阶段输入的响应",
            "固定训练好的权重，保持端点、噪声和主 SVM 的生成力不动，分别替换送入核心网络的力。交换仅在同一阶段内进行。整组三均值与相对插值的修正量是两个不同的干预。下表给出核心输出改变的标准化均方根幅度。使用插值力时还重新拟合了辅助 SVM。",
            table(logs_by_arm.loc[list(force_decoder.ARMS)].rename(index=NAMES),"模型",dict(core_from_anchor_rms="核心相对插值",swap_full_force_core_rms="交换整组三均值",swap_correction_core_rms="只交换力修正量",zero_correction_core_rms="用插值力代替生成力"),6)]
    cut=paired[paired.control==paired.arm+"_mu0"]
    cut_table=cut.groupby("arm")[["accuracy","macro_f1","core_macro_f1"]].mean().join(cut.groupby("arm")[["changed"]].sum())
    lines.append(table(cut_table.loc[list(force_decoder.ARMS)].rename(index=NAMES),"原生成力减去插值力",
                       dict(accuracy="准确率差",macro_f1="Macro-F1 差",core_macro_f1="辅助 Macro-F1 差",changed="融合改判次数"),4))
    lines+=["## 生成核心与实测核心的关系",
            "源刀用与生成端点不同的真实参考文件进行配对。误差为标准化坐标下的 RMSE。离散度比为同一阶段生成核心去中心后的 RMS 与参考核心去中心后的 RMS 的比值。1 代表这项总体散布大小相同。一个参考文件只提供一种实测实现，独立留出刀另行核验。",
            table(qtable.loc[["interp","single",*force_decoder.ARMS]].rename(index=NAMES),"方法",dict(early_error="早期参考 RMSE",late_error="晚期参考 RMSE",early_ratio="早期离散度比",late_ratio="晚期离散度比"),4),
            "独立留出刀的补充检验将实测三向力直接送入已经训练好的三维直接生成头，与同一真实文件的实测 Tucker 核心比较。只评估早晚期，各阶段等权，下面的常数为两把训练刀早、晚真实核心类均值的等权平均。这个诊断单独计算，测试分类始终使用文件本身的实测核心。",
            table(target.rename(index=names),"核验方法",dict(early_error="早期 RMSE",late_error="晚期 RMSE",avg="阶段等权 RMSE"),4),
            "## T5 早期与逐刀结果"]
    t5_counts=[]
    for seed,s in t5.groupby("seed"):
        t5_counts.append(dict(seed=seed,**{a:int((s[a]==1).sum()) for a in MAIN}))
    error=pd.DataFrame(t5_counts).set_index("seed")
    lines.append(table(error,"T5 生成种子",{a:NAMES[a] for a in ("interp","single","two","res3","direct3","res3_wide","direct3_wide")},0))
    moves=contrasts[contrasts.tool==5].groupby("arm")[["e_to_m_fixed","e_to_m_added"]].sum()
    lines.append(table(moves.rename(index=NAMES),"相对原两阶段，T5 真实早期",dict(e_to_m_fixed="原判中改回早",e_to_m_added="原判早改成中"),0))
    f=fold.query("policy=='natural' and mode=='uda'").copy()
    f=f[f.arm.isin(("two","res3","direct3","direct3_wide","res3_wide"))]
    f["row"]="T"+f.tool.astype(str)+" "+f.arm.map(NAMES)
    lines.append(table(f.sort_values(["tool","arm"]).set_index("row"),"逐刀三种子均值",dict(accuracy="融合准确率 %",macro_f1="融合 Macro-F1 %",core_macro_f1="辅助 Macro-F1 %",early_to_middle="融合早→中",middle_to_early="融合中→早",core_e_to_m="辅助早→中"),3))
    for name in ("res3","direct3"):
        seeds=contrasts[contrasts.arm==name].groupby("seed")[["accuracy","macro_f1","core_macro_f1"]].mean()
        lines.extend([NAMES[name]+"减去原两阶段，按种子比较，三把刀等权。",table(seeds,"生成种子",dict(accuracy="准确率差",macro_f1="Macro-F1 差",core_macro_f1="辅助 Macro-F1 差"),4)])
    lines.append("## 对其他训练权重及域适应设置的敏感性")
    for policy,mode in SETTINGS[1:]:
        subset=overall[(overall.policy==policy)&(overall["mode"]==mode)].set_index("arm")
        lines+=["自然文件权重、源刀直接迁移" if mode=="source" else "刀具×阶段均衡权重、批量域适应",
                table(subset.loc[["interp","single","two","res3","direct3","res3_wide","direct3_wide"]].rename(index=NAMES),"方法",dict(accuracy="准确率 %",macro_f1="Macro-F1 %"),4)]
    lines+=["## 三维输入的效果",
            f"只删除网络输入 h，同时保留插值核心与原限幅，相对原两阶段的融合准确率和 Macro-F1 差值为 {residual.accuracy-base.accuracy:+.4f} 和 {residual.macro_f1-base.macro_f1:+.4f} 个百分点。严格三维直接生成相对原版的这两项差值为 {direct.accuracy-base.accuracy:+.4f} 和 {direct.macro_f1-base.macro_f1:+.4f} 个百分点。后一个对照同时改变核心的输出形式和初始预测，只有第一个对照单独移除了 h。",
            f"直接生成组只看辅助 SVM 时，Macro-F1 为 {direct.core_macro_f1:.4f}%，原版为 {base.core_macro_f1:.4f}%。T5 三个种子的早期→中期误判在原版、保留插值核心、直接生成三组中平均为 {error.two.mean():.2f}、{error.res3.mean():.2f}、{error.direct3.mean():.2f} 个。严格三维模型对相同的力输出相同的核心，离散度和留出刀重建误差用于评价这种设定在现有预算下能够描述的局部波动。",
            f"核验旧版的交换诊断时，原程序直接交换加回插值力前的修正量，本实验从实际送入第二阶段的 float32 三均值减去插值力后再交换。两种算法的原版诊断 RMS 最大绝对差为 {logs.loc[logs.arm=='two','archived_swap_rms_difference'].max():.2g}，原版合成坐标和分类分数逐值复现。",
            "## 复现","执行 `python -B run_force_only.py --workers 3`，随后执行 `python -B score_force_only.py`。results 文件夹归档逐文件分数、合成坐标、配对干预与 T5 早期文件明细。独立测试单位为三把刀。"]
    (HERE/"M2仅三向力生成核心实验结果.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(primary.loc[list(MAIN),["accuracy","macro_f1","core_macro_f1"]].to_string())
    print(error.to_string())
    print(qtable.to_string())
    print(target.to_string())
    print(logs_by_arm[["swap_correction_core_rms","zero_correction_core_rms","swap_full_force_core_rms"]].to_string())


if __name__=="__main__":
    main()
