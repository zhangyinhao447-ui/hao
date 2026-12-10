# -*- coding: utf-8 -*-
"""Score locked predictions, refit fixed-force controls, and audit T5 early files."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from run_stage_core import HERE, OUT, SETTINGS, old, read
from report_results import metrics, table


NAMES=dict(real="仅真实数据",interp="纯插值",single="原单阶段 GAN",two="原两阶段 GAN",
           fixed_interp="仅早期核心用插值",fixed_single="仅早期核心用原单阶段",
           parallel="同损失并行生成",guided="早中期判别引导两阶段")
STAGES=np.array(["早","中","晚"])
MEASURES=["accuracy","macro_f1","core_macro_f1","core_em_auc","core_em_balanced","core_e_to_m","core_m_to_e",
          "early_to_middle","middle_to_early","late_to_middle","middle_to_late","recall_early","precision_early"]


def early_controls(meta,held,data,prev):
    # Uses source labels only. Force and late core are identical even for interpolation and single controls.
    tr,te=data["tr"],data["te"]
    q=np.load(old.HERE/"process_conditions.npy")
    spec=read(old.archive.OUT/"selected.json")[str(held)]
    keys=tuple(tuple(cfg[1:3]) for cfg in (spec["mean_config"],spec["base_configs"][0]))
    x,v,cell=old.project(meta,tr,te,spec,"wear66",q)
    fake_y=data["fake_y"]
    source_y=meta.iloc[tr].stage_code.to_numpy(int)
    y=np.r_[source_y,fake_y]
    early=fake_y==0
    combined={}
    for seed in old.SEEDS:
        base=data[f"x_two_{seed}"]
        for arm,samples in (("fixed_interp",data["x_interp_0"]),("fixed_single",data[f"x_single_{seed}"])):
            fake=base.copy()
            fake[early,3:]=samples[early,3:]
            joined=np.vstack((x,fake))
            for policy,mode in SETTINGS:
                mass=cell if policy=="balanced" else np.ones(len(tr))
                weights=np.r_[mass,prev["fake_weights_"+policy]]
                xx=joined+prev["shift_"+policy][y] if mode=="uda" else joined
                scores=old.score_heads(xx,v,y,weights,keys)
                np.testing.assert_array_equal(scores[0],data[f"s_{policy}_{mode}_two_{seed}"][0])
                combined[f"s_{policy}_{mode}_{arm}_{seed}"]=scores
    old.save_arrays(OUT/f"T{held}_early_controls.npz",combined)
    return combined


def evaluate(scores,w,y):
    m,c=scores
    s=old.archive.previous.combine(m,c,w)
    p=s.argmax(1)
    cp=c.argmax(1)
    core=metrics(y,cp)
    out=metrics(y,p)
    gap=c[:,0]-c[:,1]
    mask=y<2
    out.update(core_macro_f1=core["macro_f1"],core_em_auc=100*roc_auc_score(y[mask]==0,gap[mask]),
               core_em_balanced=50*((gap[y==0]>=0).mean()+(gap[y==1]<0).mean()),
               core_e_to_m=core["early_to_middle"],core_m_to_e=core["middle_to_early"])
    return out,p,cp


def collect():
    meta=pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    sig=read(OUT/"protocol.json")["signature"]
    rows,paired,examples,decisions,generation,guide,checks=[],[],[],[],[],[],[]
    for held in (4,5,6):
        info=read(OUT/f"T{held}.json")
        path=OUT/f"T{held}.npz"
        assert info["signature"]==sig and old.base.digest(path)==info["sha256"]
        checks.append({k:info[k] for k in ("held","sources","weight","added","legacy_full_replay_exact","frozen_no_loss_exact",
                                            "all_main_scores_exact","all_late_features_exact")})
        generation.extend(dict(tool=held,**r) for r in info["diagnostics"])
        guide.extend(dict(held=held,**r) for r in info["guide"])
        w=info["weight"]
        with np.load(path) as data,np.load(old.OUT/f"T{held}_wear66.npz") as prev:
            controls=early_controls(meta,held,data,prev)
            test=meta.iloc[data["te"]].reset_index(drop=True)
            y=test.stage_code.to_numpy(int)
            assert len(y)==928 and test.tool.eq(held).all() and test.file.is_unique
            for policy,mode in SETTINGS:
                primary=(policy,mode)==("natural","uda")
                prefix=f"s_{policy}_{mode}_"
                for seed in old.SEEDS:
                    pred,core_pred,values,saved={}, {}, {}, {}
                    group=dict(tool=held,policy=policy,mode=mode,seed=seed)
                    for arm in NAMES:
                        key=0 if arm in ("real","interp") else seed
                        store=controls if arm.startswith("fixed_") else (prev if arm=="real" else data)
                        s=store[f"{prefix}{arm}_{key}"]
                        outcome,p,cp=evaluate(s,w,y)
                        if arm not in ("real","interp") or seed==old.SEEDS[0]:
                            rows.append(dict(**{**group,"seed":key},arm=arm,**outcome))
                        pred[arm],core_pred[arm],values[arm],saved[arm]=p,cp,outcome,s
                    new=pred["guided"]
                    if held==4:
                        np.testing.assert_array_equal(new,pred["two"])
                    for arm,b in pred.items():
                        if arm=="guided":
                            continue
                        diff={k:values["guided"][k]-values[arm][k] for k in MEASURES}
                        fixed=int(((new==y)&(b!=y)).sum())
                        harmed=int(((new!=y)&(b==y)).sum())
                        np.testing.assert_allclose(diff["accuracy"],100*(fixed-harmed)/len(y),atol=1e-11)
                        paired.append(dict(**group,control=arm,**diff,changed=int((new!=b).sum()),
                                           corrected=fixed,harmed=harmed,
                                           early_middle_to_early=int(((y==0)&(b==1)&(new==0)).sum()),
                                           early_early_to_middle=int(((y==0)&(b==0)&(new==1)).sum()),
                                           core_changed=int((core_pred["guided"]!=core_pred[arm]).sum())))
                    if primary:
                        report=test[["signal_row","file","stage_code","run"]].copy()
                        report["tool"],report["seed"]=held,seed
                        for arm in NAMES:
                            report[arm]=pred[arm]
                            report["core_"+arm]=core_pred[arm]
                        decisions.append(report)
                    if primary and held==5:
                        idx=np.flatnonzero(y==0)
                        assert len(idx)==39 and w==.05
                        detail=test.iloc[idx][["file","run","signal_row"]].copy()
                        detail["seed"]=seed
                        main=saved["guided"][0]
                        detail["main_pred"]=main[idx].argmax(1)
                        # Minimum auxiliary early-minus-middle gap that beats the main score deficit.
                        threshold=(1-w)/w*(main[idx,1]-main[idx,0])
                        detail["required_core_gap"]=threshold
                        for arm in NAMES:
                            detail[arm]=pred[arm][idx]
                            detail["core_"+arm]=core_pred[arm][idx]
                        for arm in ("two","guided","parallel","fixed_interp","fixed_single"):
                            gap=saved[arm][1][idx,0]-saved[arm][1][idx,1]
                            detail[arm+"_gap"]=gap
                            fused=old.archive.previous.combine(*saved[arm],w)
                            np.testing.assert_allclose(w*(gap-threshold),fused[idx,0]-fused[idx,1],atol=2e-12)
                        examples.append(detail)
    old.write_json(OUT/"固定分支复算核验.json",checks)
    pd.concat(decisions,ignore_index=True).to_csv(OUT/"主试验逐文件判决.csv.gz",index=False,encoding="utf-8-sig")
    return (pd.DataFrame(rows),pd.DataFrame(paired),pd.concat(examples,ignore_index=True),
            pd.DataFrame(generation),pd.DataFrame(guide))


def main():
    with threadpool_limits(limits=1):
        rows,delta,t5,logs,teachers=collect()
    during=["policy","mode","arm"]
    folds=rows.groupby(during+["tool"])[MEASURES].mean().reset_index()
    totals=folds.groupby(during)[MEASURES].mean().reset_index()
    for name,data in (("逐刀逐种子指标",rows),("逐刀指标",folds),("总体指标",totals),("逐刀逐种子配对差值",delta),
                      ("T5全部早期文件判决与分差",t5),("合成核心的源刀判别诊断",logs),("源刀判别器互验",teachers)):
        data.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    main=totals.query("policy=='natural' and mode=='uda'").set_index("arm")
    effects=delta.query("policy=='natural' and mode=='uda'")
    t5rows=[]
    for seed,sub in t5.groupby("seed"):
        for arm in NAMES:
            t5rows.append(dict(seed=seed,arm=arm,
                               e_to_m=int((sub[arm]==1).sum()),e_to_l=int((sub[arm]==2).sum()),
                               core_e_to_m=int((sub["core_"+arm]==1).sum()),
                               repaired=int(((sub[arm]==1)&(sub.guided==0)).sum()),
                               introduced=int(((sub[arm]==0)&(sub.guided==1)).sum())))
    error=pd.DataFrame(t5rows)
    error.to_csv(OUT/"T5早期误判配对汇总.csv",index=False,encoding="utf-8-sig")
    audit=[]
    for arm in ("interp","single","two","parallel","fixed_interp","fixed_single"):
        for r in t5[(t5.guided!=t5[arm]) & ((t5.guided==1)|(t5[arm]==1))].to_dict("records"):
            audit.append(dict(seed=r["seed"],file=r["file"],run=r["run"],control=arm,
                              control_pred=STAGES[r[arm]],guided_pred=STAGES[r["guided"]]))
    pd.DataFrame(audit,columns=["seed","file","run","control","control_pred","guided_pred"]).to_csv(
        OUT/"T5早期误判改变文件.csv",index=False,encoding="utf-8-sig")
    results=main.loc["guided"]
    log=logs.groupby("arm").mean(numeric_only=True)
    comparison=error.groupby("arm")[["e_to_m","e_to_l","repaired","introduced"]].mean()
    m=main.loc["guided",["accuracy","macro_f1"]]
    d_interp=m-main.loc["interp",m.index]
    d_single=m-main.loc["single",m.index]
    d_match=m-main.loc["parallel",m.index]
    lines=["# M2 固定原版第一阶段，只训练区分早期与中期的 Tucker 核心",
           f"主试验中，判别引导两阶段的准确率为 {results.accuracy:.4f}%，Macro-F1 为 {results.macro_f1:.4f}%。"
           f"相对纯插值为 {d_interp.accuracy:+.4f}、{d_interp.macro_f1:+.4f} 个百分点，相对原单阶段为 {d_single.accuracy:+.4f}、{d_single.macro_f1:+.4f} 个百分点。"
           f"T5 每个种子评估同一批 39 个早期文件，纯插值、原单阶段和本版早期错判中期分别平均 {comparison.loc['interp','e_to_m']:.2f}、{comparison.loc['single','e_to_m']:.2f} 和 {comparison.loc['guided','e_to_m']:.2f} 个。",
           "## 固定条件与第二阶段的改动",
           "M2 每折两把完整源刀训练、整把第三刀测试。真实训练文件 1,856 个，测试文件 928 个，每文件取稳定区中央 4,096 点。全量源刀的早晚期各增加原阶段数的 50%（向上取整），中期增量为零。主试验沿用 3×66×8 张量、秩 (3,10,1)、自然文件权重、固定批量无监督域适应和双 SVM。T4、T5、T6 的辅助融合权重为 0、0.05、0.20。",
           "逐种子重放原两阶段的 540 次训练前向及最终生成，将各次原平均力的数值固定后仅更新核心网络。关闭新增损失可逐值复现原版合成特征。新方法仅替换 T4/T5/T6 各折 38/38/39 条合成早期记录的 30 维核心，晚期全部坐标、中期真实数据、端点和权重保持原值。原版纯插值、单阶段和两阶段均重算并逐值核对归档。新版三个设置下的主 SVM 分数均与原两阶段逐文件相同。",
           "每把源刀分别用真实早期和中期核心拟合一个类别均衡的二分类 RBF SVM。两把刀共用本折源数据确定的 Tucker 坐标。对每条源刀早期参考，在本刀真实中期中按刀路位置、进给和三向载荷选最近的文件（工况距离上限 1.5），只使用另一把源刀的二分类器评分。若实测早期得分高于该实测中期，则用 Huber 损失让合成核心复现这一早–中分差，目标上限 2，损失系数 1。分差小的实测对提供边界样本的目标，分差非正的样本仅参与原 WGAN 损失。每次仍为 180 次生成器、360 次判别器更新。中期仅用真实样本。两个生成头的结构和参数容量沿用原版，新的源刀判别器固定，仅用于训练第二阶段。",
           "同损失并行组使用完全相同的判别监督、样本、种子和更新次数，核心头额外的三维输入改用原单阶段的共享噪声条件，三均值主分支及晚期样本仍固定。另设两组只换合成早期核心的配对对照，将这些核心取自纯插值或原单阶段。所有试验在评分前固定参数，T5 是根据前期结果指定的重点刀。测试标签只用于生成完毕后的评分。先对每把刀的三个种子平均，再对三把刀等权。",
           "## 跨刀分类与真实测试核心的早中期区分",
           table(main.loc[list(NAMES)].rename(index=NAMES),"方法",dict(accuracy="融合准确率 %",macro_f1="融合 Macro-F1 %",core_macro_f1="辅助 Macro-F1 %",core_em_auc="辅助早中 AUC %",core_em_balanced="辅助早中平衡准确率 %"),4),
           "早中 AUC 只用真实测试早期和中期文件，以辅助 SVM 的早期得分减中期得分作排序分数。早中平衡准确率在相同子集比较两个类别得分。下文的早→中和中→早均为实际三分类判决。",
           f"相对同损失并行组，串联条件的准确率差为 {d_match.accuracy:+.4f} 个百分点，Macro-F1 差为 {d_match.macro_f1:+.4f} 个百分点。",
           "## T5 早期逐种子配对",
           table(error.pivot(index="seed",columns="arm",values="e_to_m").rename(columns=NAMES),"种子",
                 {NAMES[a]:NAMES[a] for a in ("interp","single","two","fixed_interp","fixed_single","parallel","guided")},0),
           "相对下列对照改用本版时，三种子合计的文件预测次数。同一文件可能重复出现。",
           table(error.groupby("arm")[["repaired","introduced"]].sum().rename(index=NAMES),"对照",dict(repaired="中→正确早期",introduced="正确早期→中"),0)]
    errors=t5[t5.two==1]
    baseline_err=len(errors)
    remaining=errors[errors.guided==1]
    margin_gain=(remaining.guided_gap-remaining.two_gap).mean()
    lines.append(f"原两阶段共出现 {baseline_err} 次早→中，涉及 {errors.file.nunique()} 个不同文件。本版仍判为中期的有 {len(remaining)} 次，其中辅助 SVM 单独正确判早 {int((remaining.core_guided==0).sum())} 次。T5 主分支系数为 0.95，辅助为 0.05。对这些仍错的样本，辅助早减中分差平均为 {remaining.guided_gap.mean():.4f}，抵消主分支所需的分差平均为 {remaining.required_core_gap.mean():.4f}，本版相对原核心的分差平均变化为 {margin_gain:+.4f}。逐文件阈值和两分支判决见结果 CSV。"
                 if len(remaining) else f"原两阶段有 {baseline_err} 次早→中，本版均已移出中期。")
    if len(remaining):
        distinct=remaining.copy()
        distinct["old_correct"]=(distinct.core_two==0).astype(int)
        distinct["new_correct"]=(distinct.core_guided==0).astype(int)
        by_file=distinct.groupby("file").agg(misses=("seed","size"),old_correct=("old_correct","sum"),
                                             new_correct=("new_correct","sum"),actual=("guided_gap","mean"),
                                             required=("required_core_gap","mean"))
        lines+=["下表只统计本版与原两阶段均误判为中期的真实早期文件。给定 T5 的融合系数，要使早期分数超过中期，辅助早减中分差须大于主分支中减早分差的 19 倍。每行的分差在该文件误判的种子上取平均。",
                table(by_file,"T5 早期文件",dict(misses="融合误判次数",old_correct="原辅助判早次数",new_correct="新辅助判早次数",
                                                actual="新版辅助分差",required="抵消主分支所需"),4)]
    changed=t5[t5.single!=t5.guided]
    if len(changed):
        entries=[f"{row.file}（种子 {row.seed}，{STAGES[row.single]}→{STAGES[row.guided]}）" for row in changed.itertuples()]
        lines.append("T5 真实早期相对原单阶段发生判决变化的记录为 "+"、".join(entries)+"。")
    else:
        lines.append("T5 全部 39 个早期文件在三个种子上与原单阶段逐文件判决相同。")
    f=folds.query("policy=='natural' and mode=='uda' and arm in ('interp','two','parallel','guided')").copy()
    f["row"]="T"+f.tool.astype(str)+" "+f.arm.map(NAMES)
    lines+=["## 逐刀检查",table(f.sort_values(["tool","arm"]).set_index("row"),"刀具和方法",
             dict(accuracy="融合准确率 %",macro_f1="融合 Macro-F1 %",early_to_middle="融合早→中",middle_to_early="融合中→早",
                  core_e_to_m="辅助早→中",core_m_to_e="辅助中→早",core_em_auc="辅助早中 AUC %"),3),
            "## 源刀判别约束是否生效",
            table(log.loc[["interp","two","parallel","guided"]].rename(index=NAMES),"方法",dict(early_core_rms="相对原早期核心 RMS",margin_mae="对实测目标分差的 MAE",correctly_ordered="源刀参考正确排序比例"),5),
            "这些分差使用参与生成监督的固定源刀判别器，仅描述优化目标的拟合。真实留出刀的区分能力单独按上表评估。",
            table(teachers.assign(row=lambda a:"留 T"+a.held.astype(str)+"，T"+a.teacher.astype(str)+" 判 T"+a.reference_tool.astype(str)).set_index("row"),
                  "训练折及判别方向",dict(early="源早期数",matched="匹配到中期",positive="实测排序正向",source_validation_auc="源刀互验 AUC"),3),
            "## 同种子差值及其他读出条件"]
    for ctrl in ("interp","single","parallel"):
        seed_diff=effects[effects.control==ctrl].groupby("seed")[["accuracy","macro_f1","core_em_auc"]].mean()
        lines+=[f"本版减去{NAMES[ctrl]}，单位为百分点。",table(seed_diff,"种子",dict(accuracy="准确率差",macro_f1="Macro-F1 差",core_em_auc="辅助早中 AUC 差"),4)]
    for policy,mode in SETTINGS[1:]:
        subset=totals[(totals.policy==policy)&(totals["mode"]==mode)].set_index("arm")
        label="自然权重、源刀直接迁移" if mode=="source" else "刀具×阶段等权、固定域适应"
        lines+=[label,table(subset.loc[["interp","single","two","parallel","guided"]].rename(index=NAMES),"方法",dict(accuracy="准确率 %",macro_f1="Macro-F1 %"),4)]
    strict=main.loc["fixed_interp",m.index]
    counts=effects.groupby("control")[["changed","corrected","harmed"]].sum()
    lines+=["## 本轮判读",
            f"在相同主分支和晚期核心下，仅把早期生成核心换成插值即可得到 {strict.accuracy:.4f}% / {strict.macro_f1:.4f}%。本版相对这一配对对照的差值为 {m.accuracy-strict.accuracy:+.4f} 和 {m.macro_f1-strict.macro_f1:+.4f} 个百分点。整体高于完整纯插值的均值不能单独归功于新版早期核心。",
            f"相对原两阶段，真实留出刀的辅助早中排序 AUC 从 {main.loc['two','core_em_auc']:.4f}% 变为 {results.core_em_auc:.4f}%，二分类平衡准确率从 {main.loc['two','core_em_balanced']:.4f}% 变为 {results.core_em_balanced:.4f}%。三分类的辅助 Macro-F1 从 {main.loc['two','core_macro_f1']:.4f}% 变为 {results.core_macro_f1:.4f}%。这些指标分别评价排序、早中二分类和完整三分类。",
            f"三把刀、三个种子的主试验中，串联版与同损失并行版共有 {int(counts.loc['parallel','changed'])} 次最终判决差异。本版相对原单阶段纠正 {int(counts.loc['single','corrected'])} 次、新增 {int(counts.loc['single','harmed'])} 次误判。原版主分支、既定融合权重和这三把刀定义了本次结论的适用范围。",
            "## 复现","本目录执行 `python -B run_stage_core.py --workers 3`，随后执行 `python -B score_stage_core.py`。results 中保存各折合成特征、逐文件分数和判决、仅替换早期核心的对照、T5 早期文件明细及分支一致性核验。独立测试单位为三把刀。"]
    (HERE/"M2固定主分支早中期核心实验结果.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(main[["accuracy","macro_f1","core_macro_f1","core_em_auc","core_em_balanced"]].to_string())
    print(error.pivot(index="seed",columns="arm",values="e_to_m").to_string())
    print(log[["early_core_rms","margin_mae","correctly_ordered"]].to_string())


if __name__=="__main__":
    main()
