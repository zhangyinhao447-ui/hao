"""Offline scoring after verification of the full H round. No result is used to refit a model."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import shared_transfer as exp
from shared_transfer import HERE, OUT, old
from run_augmentation import verified
from late_generation import SEEDS

NAMES = {"A":"仅整体统计特征","B":"源刀 Tucker 融合","C":"旧版按阶段平移",
         "D":"共享张量，无阶段对齐项","E":"共享张量＋阶段对齐（无增强）",
         "time":"时间比例纯插值","wear":"磨损增量纯插值","single":"并行单阶段 GAN",
         "two":"串联两阶段 GAN","mono":"串联两阶段 GAN＋单调性"}
PAIR = [("B","A"),("C","B"),("D","B"),("E","D"),("E","C"),("time","E"),("wear","time"),("wear","E"),
        ("single","wear"),("two","single"),("two","wear"),("mono","two"),("mono","wear"),("mono","E")]
RANDOM = ("single","two","mono")
STAGES = np.array(["早期","中期","晚期"])
METRICS = ["准确率","Macro-F1","早期召回","中期召回","晚期精确率","晚期召回","晚期F1","晚到中","中到晚"]


def measure(y, pred):
    p,r,f,_ = precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    cm = confusion_matrix(y,pred,labels=[0,1,2])
    return dict(zip(METRICS,[100*np.mean(y==pred),100*f.mean(),100*r[0],100*r[1],
                             100*p[2],100*r[2],100*f[2],int(cm[2,1]),int(cm[1,2])]))


def csv(frame,name):
    frame.to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.8f")


def table(frame, cols, digits=3):
    vals = frame.loc[:,cols]
    def fmt(a):
        if isinstance(a,(float,np.floating)):
            if np.isnan(a):
                return "—"
            if abs(a) < .5*10**(-digits):
                a = 0.
            return f"{a:.{digits}f}"
        return str(a)
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"|".join("---" for c in cols)+"|"]+
                    ["| "+" | ".join(map(fmt,row))+" |" for row in vals.itertuples(index=False,name=None)])


def main():
    for h in (4,5,6):
        verified(OUT/f"H_T{h}.npz")
    meta = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    scores, predictions, branches, pseudo, plans, curves, ordering, locks = [],[],[],[],[],[],[],[]
    saved, true, ganlog = {},{},[]
    for h in (4,5,6):
        p = OUT/f"baseline_T{h}.npz"
        lock = verified(p)
        w = lock["weight"]
        with np.load(p) as z:
            tr,te = z["tr"],z["te"]
            y = meta.stage_code.to_numpy()[te]
            sy = z["source_y"]
            assert np.all(meta.tool.to_numpy()[te]==h) and np.all(meta.tool.to_numpy()[tr]!=h)
            assert np.array_equal(meta.stage_code.to_numpy()[tr],sy) and len(te)==928 and len(tr)==1856
            true[h] = y
            cases = {arm:(z["scores_"+arm],z["pred_"+arm]) for arm in "ABCDE"}
            tx, vx = z["source_x"], z["target_x"]
        for rec in lock["shared"]["E"]["pseudo"]:
            ids = np.asarray(rec["ids"],dtype=int)
            pp = np.asarray(rec["labels"],dtype=int)
            for k in range(3):
                sel = ids[pp==k]
                hits = int(np.sum(y[sel]==k))
                pseudo.append(dict(测试刀=h,轮次=rec["round"],预测阶段=STAGES[k],入选=len(sel),正确=hits,
                                   精确率=100*hits/len(sel) if len(sel) else np.nan,
                                   实际类别覆盖率=100*hits/np.sum(y==k)))
        locks.append(dict(测试刀=h,核心权重=w,旧权重=lock["archive_reference_weight"],
                          初始秩=str(lock["rank"]),冻结包SHA256=lock["sha256"]))
        expected_fakes = (sum(sy==2)+1)//2
        for stage in "FGH":
            path = OUT/f"{stage}_T{h}.npz"
            doc = verified(path)
            assert doc["dependencies"]["mapping"] == lock["sha256"]
            assert doc["fake_counts"] == [0,0,expected_fakes]
            with np.load(path) as z:
                if stage == "F":
                    left,right,donor = z["left"],z["right"],z["donor"]
                    assert np.all(np.isin(left,tr)) and np.all(np.isin(right,tr))
                    assert np.all(meta.tool.to_numpy()[left]==donor) and np.all(meta.tool.to_numpy()[right]==donor)
                    assert np.all(meta.stage_code.to_numpy()[left]==2) and np.all(meta.stage_code.to_numpy()[right]==2)
                    src_idx = {raw:i for i,raw in enumerate(tr)}
                    a = tx[[src_idx[i] for i in left]]
                    b = tx[[src_idx[i] for i in right]]
                    for key,frac in (("time","time_fraction"),("wear","wear_fraction")):
                        np.testing.assert_allclose(a+z[frac][:,None]*(b-a),z["samples_"+key],atol=2e-12)
                    for i in range(len(left)):
                        plans.append(dict(测试刀=h,源刀=int(donor[i]),端点A=meta.file.iloc[left[i]],
                                          端点B=meta.file.iloc[right[i]],生成时间秒=z["time"][i],拟合磨损=z["wear"][i],
                                          时间权重=z["time_fraction"][i],磨损权重=z["wear_fraction"][i],
                                          权重绝对差=abs(z["time_fraction"][i]-z["wear_fraction"][i])))
                    for c in doc["sources"]:
                        curves.append(dict(测试刀=h,源刀=c["tool"],可用区间=c["eligible_intervals"],
                              晚期实测=c["n_real_late"],可作判别参照的不同实测文件数=c["real_critic_reference_count"],
                              截距=c["beta"][0],一次项=c["beta"][1],二次项=c["beta"][2],
                              线性分块MAE=c["released_label_block_cv_mae"]["1"],二次分块MAE=c["released_label_block_cv_mae"]["2"],
                              R分块相关=c["block_oof_spearman"],R分块MAE=c["block_oof_mae_um"]))
                for key in doc["logs"]:
                    cases[key] = (z["scores_"+key],z["pred_"+key])
                    arm,*seed = key.split("_")
                    logs = doc["logs"][key]
                    n = sum(g["pairs"] for g in logs)
                    for g in logs:
                        assert g["pairs"] > 0
                        if arm in RANDOM:
                            assert g["steps"]==180 and g["critic_steps"]==360
                            ganlog.append(dict(测试刀=h,模型=arm,种子=int(seed[0]),源刀=g["tool"],
                                               生成器参数=g["parameters"],判别器参数=g["critic_parameters"],
                                               生成器更新=g["steps"],判别器更新=g["critic_steps"],
                                               有序样本对批次数=g["mono_active_batches"],核心响应RMS=g["link_rms"]))
                    ordering.append(dict(测试刀=h,方法=arm,种子=int(seed[0]) if seed else 0,比较对=n,
                        同一估计器逆序率=100*sum(g["violations"] for g in logs)/n,
                        归一化单调损失=sum(g["hinge"]*g["pairs"] for g in logs)/n,
                        阶段一修正引起核心RMS=np.mean([g.get("link_rms",np.nan) for g in logs])))
        assert len(cases)==16
        for key,(both,pred) in cases.items():
            arm,*seed = key.split("_")
            s = int(seed[0]) if seed else 0
            np.testing.assert_array_equal((both[0] if arm=="A" else exp.fuse(both,w)).argmax(1),pred)
            assert len(pred)==len(y) and np.isfinite(both).all()
            saved[h,arm,s] = pred
            scores.append(dict(测试刀=h,方法=arm,种子=s,**measure(y,pred)))
            for j,head in enumerate(both):
                branches.append(dict(测试刀=h,方法=arm,种子=s,分支=["整体","核心"][j],**measure(y,head.argmax(1))))
            predictions.append(pd.DataFrame(dict(测试刀=h,方法=arm,种子=s,文件=meta.file.iloc[te].to_numpy(),
                         真实阶段=STAGES[y],预测阶段=STAGES[pred],整体分支=STAGES[both[0].argmax(1)],
                         核心分支=STAGES[both[1].argmax(1)] if len(both)>1 else "")))

    raw = pd.DataFrame(scores)
    folds = raw.groupby(["方法","测试刀"],as_index=False)[METRICS].mean()
    overall = folds.groupby("方法")[METRICS].mean().reindex(NAMES).reset_index()
    overall["实验配置"] = overall["方法"].map(NAMES)
    pr = pd.concat(predictions,ignore_index=True)
    assert len(raw)==48 and len(pr)==44544 and len(pd.DataFrame(plans))==586
    pairrows = []
    differences = []
    for arm,ref in PAIR:
        for h in (4,5,6):
            y=true[h]
            file = meta.loc[meta.tool==h,"file"].to_numpy()
            for s in SEEDS if arm in RANDOM or ref in RANDOM else (0,):
                a,b = saved[h,arm,s if arm in RANDOM else 0],saved[h,ref,s if ref in RANDOM else 0]
                ar,br = measure(y,a),measure(y,b)
                changed = np.flatnonzero(a!=b)
                pairrows.append(dict(方法=arm,参照=ref,测试刀=h,种子=s,改判数=len(changed),
                           纠正=int(np.sum((a==y)&(b!=y))),新增错误=int(np.sum((b==y)&(a!=y))),
                           **{k:ar[k]-br[k] for k in METRICS}))
                for i in changed:
                    differences.append(dict(方法=arm,参照=ref,测试刀=h,种子=s,文件=file[i],真实=STAGES[y[i]],
                              参照预测=STAGES[b[i]],新预测=STAGES[a[i]]))
    pairraw=pd.DataFrame(pairrows)
    paircols=["改判数","纠正","新增错误"]+METRICS
    pairfold=pairraw.groupby(["方法","参照","测试刀"],as_index=False)[paircols].mean()
    pair=pairfold.groupby(["方法","参照"])[paircols].mean().reindex(PAIR).reset_index()
    for _,r in pair.iterrows():
        d=overall.set_index("方法").loc[r["方法"],METRICS].astype(float)-overall.set_index("方法").loc[r["参照"],METRICS].astype(float)
        np.testing.assert_allclose(d.to_numpy(),r[METRICS].astype(float).to_numpy(),atol=1e-9)
    q=pd.DataFrame(ordering)
    c=pd.DataFrame(curves)
    p=pd.DataFrame(plans)
    anchors = p.groupby("测试刀").权重绝对差.agg(["mean","max"]).reset_index().rename(columns={"mean":"权重绝对差均值","max":"权重绝对差最大值"})
    ordermean=q.groupby(["方法","测试刀"])[["同一估计器逆序率","归一化单调损失","阶段一修正引起核心RMS"]].mean().groupby("方法").mean()
    gl=pd.DataFrame(ganlog)
    assert len(gl)==54 and not gl.duplicated(["测试刀","模型","种子","源刀"]).any()
    assert gl.groupby(["测试刀","种子","源刀"])[["生成器参数","判别器参数"]].nunique().eq(1).all().all()
    checks = dict(target_files=int(meta.file.nunique()),file_predictions=len(pr),fold_config_seed_evaluations=len(raw),
                  frozen_E_maps=len(locks),endpoint_plan_rows=len(p),GAN_fits=len(gl),archive_branch_scores_verified=True,
                  weights={int(r["测试刀"]):r["核心权重"] for r in locks},
                  protocol_sha256=old.base.digest(OUT/"protocol.json"))
    old.write_json(HERE/"完成核验.json",checks)
    for frame,name in [(raw,"逐刀逐种子.csv"),(folds,"逐刀效果.csv"),(overall,"总体效果.csv"),
                       (pd.DataFrame(branches),"两个分支.csv"),(pd.DataFrame(pseudo),"伪标签离线核验.csv"),
                       (c,"晚期曲线与估计器.csv"),(p,"固定增强端点.csv"),(q,"生成顺序核验.csv"),(gl,"GAN训练核验.csv"),
                       (pairraw,"逐刀逐种子配对差.csv"),(pair,"配对效果.csv"),(pd.DataFrame(locks),"冻结映射索引.csv"),
                       (pd.DataFrame(differences),"配对改判文件.csv.gz"),(pr,"逐文件预测.csv.gz")]:
        csv(frame,name)
    late_errors=pr[((pr.真实阶段=="晚期")&(pr.预测阶段=="中期"))|((pr.真实阶段=="中期")&(pr.预测阶段=="晚期"))]
    csv(late_errors,"中晚期误判文件.csv.gz")
    a=table(overall,["方法","实验配置","准确率","Macro-F1","晚期精确率","晚期召回","晚期F1"])
    sub=table(pair,["方法","参照","准确率","Macro-F1","晚期F1","晚到中","中到晚"])
    per=folds.set_index(["方法","测试刀"]).reindex([(n,h) for n in NAMES for h in (4,5,6)]).reset_index()
    dt=table(per,["方法","测试刀","准确率","Macro-F1","晚期精确率","晚期召回","晚到中","中到晚"],2)
    sums=overall.set_index("方法")
    delta=pair.set_index(["方法","参照"])
    latefold=folds.set_index(["方法","测试刀"])
    gs=pairraw.query("方法=='two' and 参照=='single'")
    hs=pairraw.query("方法=='mono' and 参照=='two'")
    interp_changes=pairraw.query("方法=='wear' and 参照=='time'")["改判数"].sum()
    seed_pattern="、".join(f"{n:+.3f}" for n in gs.groupby("种子",sort=False)["Macro-F1"].mean())
    best=sums["Macro-F1"].idxmax()
    txt=["# M2 全量真实样本与晚期增强八轮配对实验","",
         "M2 的 T4、T5、T6 轮流整刀留出。每折 1,856 个有标签源刀实测文件与 928 个匿名真实目标文件，每个文件取同一稳定区中央 4,096 点。早、中、晚期共 114、2,085、585 个文件。目标刀磨损、标签和文件顺序不进入适应或生成。先完成全部 A–E 并冻结，再依次运行所有折的 F、G、H。","",
         "## 主要发现","",
         f"无增强时，加入源刀 Tucker 波动分支（B 对 A）的三刀 Macro-F1 变化为 {delta.loc[('B','A'),'Macro-F1']:+.3f} 个百分点。新版阶段约束（E 对 D）的变化为 {delta.loc[('E','D'),'Macro-F1']:+.3f} 个百分点，T5 与 T6 分别变化 {latefold.loc[('E',5),'Macro-F1']-latefold.loc[('D',5),'Macro-F1']:+.3f}、{latefold.loc[('E',6),'Macro-F1']-latefold.loc[('D',6),'Macro-F1']:+.3f} 个百分点。最高 Macro-F1 出现在 {best}（{sums.loc[best,'Macro-F1']:.3f}%）。","",
         f"两种插值在 2,784 个不同实测文件上有 {interp_changes} 次不同判决，{len(p)} 个生成位置的权重绝对差均值为 {p.权重绝对差.mean():.6f}。串联两阶段相对磨损插值的 Macro-F1 差为 {delta.loc[('two','wear'),'Macro-F1']:+.3f} 个百分点，相对并行单阶段为 {delta.loc[('two','single'),'Macro-F1']:+.3f} 个百分点。三刀、三种子共 8,352 次配对判决有 {gs.改判数.sum()} 次变化，纠正 {gs.纠正.sum()} 次、新增 {gs.新增错误.sum()} 次。三个种子的 Macro-F1 差依次为 {seed_pattern} 个百分点。","",
         f"开启单调性约束相对关闭时产生 {hs.改判数.sum()} 次不同判决。使用同一磨损估计器核验，关闭和开启时逆序率分别为 {ordermean.loc['two','同一估计器逆序率']:.5f}%、{ordermean.loc['mono','同一估计器逆序率']:.5f}%。H 对无增强 E 的晚期 F1 差为 {delta.loc[('mono','E'),'晚期F1']:+.3f} 个百分点，早期召回由 {sums.loc['E','早期召回']:.3f}% 变为 {sums.loc['mono','早期召回']:.3f}%，三类 Macro-F1 变化 {delta.loc[('mono','E'),'Macro-F1']:+.3f} 个百分点。T4 早期召回由 {latefold.loc[('E',4),'早期召回']:.2f}% 变为 {latefold.loc[('mono',4),'早期召回']:.2f}%。T5 的中期误报晚期由 {latefold.loc[('E',5),'中到晚']:.0f} 个变为三种子平均 {latefold.loc[('mono',5),'中到晚']:.2f} 个。","",
         "## 八轮与总体效果","",
         "A–E 分别为五轮实测对照。F 比较 time / wear，G 比较 wear / single / two，H 比较 two / mono。各轮共用的参照只拟合一次，八轮共十种配置。单位为 %。每刀先等权平均三个 GAN 种子，再对三把刀等权。确定性组每刀只评分一次。","",a,"",
         "## 同文件配对差","",
         "每行是方法减参照。分类指标单位为百分点，混淆数为每把刀的平均文件数变化。逐刀、逐种子及具体文件见同目录 CSV。", "", sub,"",
         "## 逐刀结果","",dt,"",
         "## 真实样本迁移与伪标签","",
         "分类器用历史双源互验选定的秩 3×10×1、两个 RBF-SVM 的 C 和核宽度。实测 SVM 等权，Tucker 训练的源刀×阶段均衡。以新版 D 的两源刀双向互验在 0 至 0.5 的 0.05 间隔网格上重新选择融合权重，首要指标是平均 Macro-F1，随后是最差方向和较小权重。B–H 每折共享此权重，A 仅读整体分支。A/B/C 对应分支分数在融合前重算，并与全量旧版归档逐元素核验。旧版融合权重与本次可能不同。","",
         table(pd.DataFrame(locks),["测试刀","核心权重","旧权重","初始秩"],2),"",
         "D 与 E 共用源域均衡 Tucker 初始化、同一批次、72 步优化、正交按模态映射与共享基。D、E 都保留两域重构和源阶段对比方差。每 24 步更新一轮，只有 E 加入源与可信目标同阶段中心约束。图用两种实测特征共同构建 15 近邻、20 次标签传播。三方一致后依阶段取前 25% / 50%，至少三个候选才估计该阶段中心。下表是最终发生对齐时的入选质量，标签仅在训练完成后用于核验。","",
         table(pd.DataFrame(pseudo).query("轮次==2"),["测试刀","预测阶段","入选","正确","精确率","实际类别覆盖率"],2),"",
         "## 磨损插值与生成检查","",
         "每把源刀单独使用发布的晚期 VB 标签，对从首个晚期文件起算的分钟数拟合非负截距、一次项和二次项。发布标签含测点间插值，因此分块误差衡量对发布轨迹的拟合。端点在同一源刀晚期，相隔不超过 40 个加工文件，标准化工况距离不超过 1.5，曲线端点磨损差至少 5 µm；区间内部保留相近工况实测参照用于判别器训练。每折合成源晚期数的一半，向上取整，分别为 186、205、195 个。各组端点、时刻、总数、单位训练权重完全配对。","",
         table(anchors,["测试刀","权重绝对差均值","权重绝对差最大值"],6),"",
         table(c,["测试刀","源刀","晚期实测","可用区间","二次项","R分块相关","R分块MAE"],5),"",
         "每个 GAN 在一把源刀内拟合，三个初始化分别为 42、2026、3407。并行单阶段的局部残差头读种子整体特征和共享噪声组成的三维条件，串联组输入实际生成的三维整体特征。两组核心均保留插值种子，网络容量、随机流、训练参照与损失匹配。每个模型 180 次生成器更新、360 次判别器更新。两判别器以实测晚期样本为参照，WGAN-GP 系数 10，并用实测分布矩和偏离种子惩罚。H 仅把单调损失权重由 0 改为 0.5。顺序损失比较同刀、相近工况且条件相差至少 5 µm 的合成特征，使用由本刀实测晚期特征拟合并固定的岭回归磨损估计器。","",
         table(ordermean.reset_index(),["方法","同一估计器逆序率","归一化单调损失","阶段一修正引起核心RMS"],6),"",
         "逆序率为同一估计器下的顺序核验，并非独立的物理磨损测量。核心响应 RMS 为将实际生成的整体特征换回种子整体特征时核心输出的变化。仅串联模型有该连接。三个独立测试对象是三把刀，GAN 种子代表训练波动。研究结论适用于可事先取得一批匿名目标信号的情形。","",
         "## 复现与归档","",
         "在本目录依次执行 python run_baselines.py、python run_augmentation.py、python score_eight.py。results 中保留各折冻结映射、源与目标特征、预测分数、生成特征、协议与 SHA-256。冻结映射包含三个 M、三个 U 及特征尺度。逐文件预测、中晚期误判和配对改判清单均为 UTF-8 CSV 的 gzip 压缩文件。"]
    (HERE/"八轮实验结果.md").write_text("\n".join(txt)+"\n",encoding="utf-8")
    print(table(overall,["方法","准确率","Macro-F1","晚期精确率","晚期召回","晚期F1"],4),flush=True)
    print(checks,flush=True)


if __name__=="__main__":
    main()
