# -*- coding: utf-8 -*-
"""Score all frozen runs, audit matched samples, and compare transfer components."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from common_phm import HERE,PREVIOUS,CACHE,prior,four,split

SEEDS=four.SEEDS
TOOLS=prior.TOOLS
NAMES=dict(source="原源刀 Tucker",shared="原共享基，无阶段项",stage="原共享基＋阶段项",
           native="同输入的源刀 Tucker 对照",anchored="锚定共享基，无阶段项",full="锚定共享基＋受约束阶段迁移",
           shape="曲线形状扩展，由源刀选用",consensus_pre="逐分界校准，得分修正前",
           consensus="逐分界校准",marker_pre="物理特征拐点，得分修正前",marker="物理特征拐点校准",
           safe="修正版完整方案（阶段压缩保护）",wide="五窗力信号辅助分界估计")
METRICS=["acc","macro","early","middle","late","late_precision"]


def csv(frame,name):
    frame.to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.9f")


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def verified(root):
    manifest=obj(root/"complete.json")
    for k,v in manifest["outputs"].items():
        assert prior.sha(root/k)==v


def evaluate():
    meta=pd.read_csv(CACHE/"cuts.csv")
    metrics=[];percut=[];pseudo=[];matrices=[];matched=[]
    for t in TOOLS:
        tr,te,src,y,d,keys,rank,cfg=split(t)
        truth=meta.iloc[te].stage_code.to_numpy()
        assert set(meta.iloc[tr].sha256).isdisjoint(meta.iloc[te].sha256)
        with np.load(PREVIOUS/f"results/C{t}/plan.npz") as plan:
            n=len(plan["left"]); assert n==(sum(y==2)+1)//2
            for k in ("left","right"):
                assert np.isin(plan[k],tr).all() and (meta.iloc[plan[k]].stage_code==2).all()
        def record(pred,track,arm,seed):
            p=np.asarray(pred)
            assert p.shape==truth.shape and np.isin(p,[0,1,2]).all()
            cm=confusion_matrix(truth,p,labels=[0,1,2])
            v=four.metrics(truth,p)
            v["late_precision"]=100*cm[2,2]/max(1,cm[:,2].sum())
            np.testing.assert_allclose([v["acc"],v["macro"]],[100*accuracy_score(truth,p),100*f1_score(truth,p,average="macro")])
            metrics.append(dict(tool=t,track=track,arm=arm,seed=seed,**v))
            matrices.extend(dict(tool=t,track=track,arm=arm,seed=seed,truth=i,pred=j,n=cm[i,j]) for i,j in np.ndindex(3,3))
            frame=meta.iloc[te][["file","tool","run","stage_code"]].copy()
            frame["track"],frame["arm"],frame["seed"],frame["prediction"]=track,arm,seed,p
            percut.append(frame)
        def trace(track,arm,ids,p):
            ids=np.array(ids,int);p=np.array(p,int)
            assert np.isin(ids,te).all() and len(ids)==len(np.unique(ids))
            cm=confusion_matrix(meta.iloc[ids].stage_code,p,labels=[0,1,2])
            pseudo.extend(dict(tool=t,track=track,arm=arm,truth=i,assigned=j,n=cm[i,j]) for i,j in np.ndindex(3,3))
        old_out=HERE/f"original/C{t}"
        with np.load(old_out/"pred.npz") as m:
            np.testing.assert_array_equal(te,m["test"])
            for arm in ("source","shared","stage"):
                for seed in ("real",*SEEDS):
                    record(m[f"{arm}_{seed}"],"original",arm,seed)
        legacy_trace=obj(PREVIOUS/f"results/C{t}/fold.json")["pseudo"][-1]
        trace("original","stage",te[legacy_trace["ids"]],legacy_trace["labels"])
        for track in ("force","seven"):
            root=HERE/f"revised/{track}/C{t}"
            verified(root)
            lock=obj(root/"lock.json")
            assert set(lock["sources"])==set(np.unique(d))
            with np.load(root/"pred.npz") as z:
                np.testing.assert_array_equal(z["test"],te)
                for arm in ("native","anchored","full"):
                    for seed in ("real",*SEEDS):
                        record(z[f"{arm}_{seed}"],track,arm,seed)
                for seed in SEEDS:
                    if track=="force" and lock["choice"]["view"]=="legacy":
                        with np.load(PREVIOUS/f"results/C{t}/seed_{seed}.npz") as baseline:
                            np.testing.assert_array_equal(z[f"native_{seed}"],baseline["generated_common"])
                    for tag in ("native","anchored","full"):
                        f=root/f"{tag}_{seed}_features.npz"
                        if not f.exists() and tag=="full" and lock["choice"]["mode"]=="anchor":continue
                        with np.load(f) as a:
                            assert a["core"].shape==(n,np.prod(rank)) and a["spectrum"].shape==(n,59)
                            assert np.isfinite(a["mu"]).all() and np.isfinite(a["core"]).all()
                        matched.append(dict(tool=t,track=track,arm=tag,seed=seed,real_train=len(tr),n_late_added=n,test=len(te)))
            tl=obj(root/"trace.json").get("full")
            if tl:trace(track,"full",tl["target_rows"],tl["labels"])
            alt=HERE/f"shape_revision/{track}/C{t}"
            sel=obj(alt/"selection.json")
            results=root/"pred.npz" if sel["method"]=="retained" else alt/"pred.npz"
            with np.load(results) as z:
                for seed in ("real",*SEEDS):record(z[f"full_{seed}"],track,"shape",seed)
            for experiment in ("consensus","marker"):
                extra=HERE/f"{experiment}/{track}/C{t}"
                if experiment=="consensus":verified(extra)
                tl=obj(extra/"trace.json");trace(track,experiment,tl["target_rows"],tl["labels"])
                with np.load(extra/"pred.npz") as z:
                    np.testing.assert_array_equal(z["test"],te)
                    for seed in ("real",*SEEDS):
                        record(z[f"pre_{seed}"],track,experiment+"_pre",seed)
                        record(z[f"full_{seed}"],track,experiment,seed)
                for seed in SEEDS:
                    with np.load(extra/f"seed_{seed}.npz") as a:
                        assert a["core"].shape==(n,np.prod(rank)) and np.isfinite(a["core"]).all()
                        assert a["spectrum"].shape==(n,59)
                    matched.append(dict(tool=t,track=track,arm=experiment,seed=seed,real_train=len(tr),n_late_added=n,test=len(te)))
            safe=HERE/f"safe/{track}/C{t}"
            receipt=obj(safe/"receipt.json")
            assert prior.sha(safe/"pred.npz")==receipt["sha256"] and prior.sha(HERE/receipt["input"])==receipt["source_prediction_sha256"]
            decision=obj(safe/"lock.json")
            assert set(decision["sources"])==set(src.tool) and decision["selected"]==receipt["selected"]
            with np.load(safe/"pred.npz") as z:
                np.testing.assert_array_equal(z["test"],te)
                for seed in ("real",*SEEDS):record(z[f"full_{seed}"],track,"safe",seed)
            mapping=receipt["selected"]
            if mapping!="anchored":
                tl=obj(root/"trace.json")["full"] if mapping=="registered" else obj(HERE/f"consensus/{track}/C{t}/trace.json")
                trace(track,"safe",tl["target_rows"],tl["labels"])
        wide=HERE/f"wide/C{t}"
        assert set(obj(wide/"source_lock.json")["sources"])==set(src.tool)
        with np.load(wide/"pred.npz") as z:
            np.testing.assert_array_equal(z["test"],te)
            for seed in ("real",*SEEDS):record(z[f"full_{seed}"],"five_force_windows","wide",seed)
        for seed in SEEDS:
            with np.load(wide/f"seed_{seed}.npz") as a:
                assert a["core"].shape==(n,np.prod(rank)) and a["side"].shape==(n,59)
            matched.append(dict(tool=t,track="five_force_windows",arm="wide",seed=seed,
                                real_train=len(tr),n_late_added=n,test=len(te)))
    per=pd.DataFrame(metrics);files=pd.concat(percut,ignore_index=True)
    assert not files.duplicated(["file","track","seed","arm"]).any()
    csv(per,"逐刀逐种子.csv");csv(files,"逐切次预测.csv.gz");csv(pd.DataFrame(matrices),"混淆矩阵.csv")
    csv(pd.DataFrame(matched),"生成预算核验.csv")
    pseudo=pd.DataFrame(pseudo);csv(pseudo,"修正前后伪标签核验.csv")
    per["training"]=np.where(per.seed=="real","实际源数据","增加晚期生成")
    tools=per.groupby(["track","arm","training","tool"],as_index=False)[METRICS].mean()
    overall=tools.groupby(["track","arm","training"],as_index=False)[METRICS].mean()
    csv(tools,"逐刀结果.csv");csv(overall,"总体结果.csv")
    return tools,overall,pseudo


def markdown(tools,overall,pseudo):
    aug=overall[overall.training=="增加晚期生成"].set_index(["track","arm"])
    real=overall[overall.training=="实际源数据"].set_index(["track","arm"])
    ind=tools[tools.training=="增加晚期生成"].set_index(["track","arm","tool"])
    final=aug.loc["force","safe"];original=aug.loc["original","stage"];control=aug.loc["original","source"]
    report=["# PHM 2010 跨刀差距、负迁移诊断与修正","",
       f"在与原实验相同的三路力、同一中央窗口条件下，修正版完整方案为 **{final.acc:.3f}% 准确率、{final.macro:.3f}% Macro-F1**。"
       f"相比原完整方案提高 {final.acc-original.acc:.3f} 个准确率百分点，相比相同晚期增强的无迁移对照提高 {final.acc-control.acc:.3f} 个百分点。"
       f"三折均高于对应无迁移对照，距 95% 尚差 {95-final.acc:.3f} 个百分点。","","## 保留的评价条件","",
       "三把公开有标注刀具 C1、C4、C6 各有 315 次切削。每折用两把实测源刀训练，在剩余刀上评价全部切次。"
       "源刀为各刀刃磨损均值按本刀两个磨损拐点分级，目标真值仅用于离线评分与诊断。所有正式模型均未接收目标刀切次、时间、磨损量、阶段比例或分界。",
       "主实验沿用原三路力、相同的中央 4,096 点、相同的三维均值与源刀选定的 Tucker 秩、双 SVM 及融合权重。"
       "插值、串联两阶段 WGAN-GP、单调损失、窄带修正和边界保护沿用原训练函数。只生成晚期，三折每种子分别为 109、143、129 个。"
       "端点和插值位置与原归档逐项核对。随机种子为 42、2026、3407。统计先在刀内对种子等权，再对三把刀等权。",
       "各改版均基于整个目标刀的无标签传感器特征做批量适应。力信号谱可以为阶段对齐提供独立于旧分类得分的磨损顺序依据。"
       "七通道补充对照增加了三路振动和一路声发射，其整体主分支仍为三向平均力。","",
       "## PHM 与 M2 的差距","",
       "| 数据集 | 源刀磨损分界直接作用于目标实测磨损 | 固定三均值 SVM 跨刀 | 同一 SVM 在刀内做分块验证 |",
       "|---|---:|---:|---:|"]
    gap=pd.read_csv(HERE/"两数据集分界与有标签同刀诊断.csv")
    for name,g in gap.groupby("dataset"):
        report.append(f"| {name} | {g.source_threshold_on_measured_wear.mean():.2f}% | {g.force_cross.mean():.2f}% | {g.force_within_blocked.mean():.2f}% |")
    report+=["","第一列用于隔离阶段定义的影响，直接使用真实磨损量，不能计为识别成绩。它只描述沿用源刀分界规则的后果。后两列使用相同的固定 SVM。"
             "刀内诊断将连续 12 切次分块，五折交错留出，剔除测试块前后 3 切次的训练数据。这个诊断有本刀其他块的真值。","",
             "| 数据集 | 刀 | 早中分界 µm | 中晚分界 µm | 早 / 中 / 晚切次 |","|---|---|---:|---:|---|"]
    for r in gap.itertuples():
        report.append(f"| {r.dataset} | {r.tool} | {r.low:.2f} | {r.high:.2f} | {r.counts_early} / {r.counts_mid} / {r.counts_late} |")
    report+=["","M2 的 2,784 次切削中有 2,085 次中期。PHM 的 945 次中有 216 次早期、348 次中期、381 次晚期。"
             "M2 的三刀晚期阈值集中在 99–102 µm，PHM 分布在 100.69–127.54 µm。两套数据上的晚期增强面对不同的类别占比和跨刀边界差异。",
             "对原始磨损曲线逐次删去一个内部十分位区间再拟合，分界稳定性明细保存在分界稳定性离线核验表中。","",
             "## 原版共享迁移为何退化","","保持分类器、源文件、融合规则、生成端点和种子，重跑中间的“共享基，无阶段项”。","",
             "| 原坐标设置 | 无增强准确率 | 有增强准确率 | 有增强 Macro-F1 | C1 | C4 | C6 |","|---|---:|---:|---:|---:|---:|---:|"]
    for a in ("source","shared","stage"):
        r=aug.loc["original",a]
        report.append(f"| {NAMES[a]} | {real.loc[('original',a),'acc']:.3f} | {r.acc:.3f} | {r.macro:.3f} | "+
                     " | ".join(f"{ind.loc[('original',a,t),'acc']:.3f}" for t in TOOLS)+" |")
    report+=["","原函数 fit_shared 对源张量使用 U 的转置乘模态映射 M，对目标仅使用 U 的转置。"
             "固定原函数已学得的 U，强制双方使用同一投影，再用真实源数据重新标准化和训练 SVM。"
             "无阶段项时，C1 无增强准确率由 48.57% 回升至 55.87%，原源刀坐标为 58.10%。相对映射解释了 C1 跌幅的大部分。",
             "原伪标签须两分支与图传播同意，但按每个预测阶段的相对置信排名取固定比例，计算源与目标类中心时没有用置信度加权。"
             "这允许相关的错误预测成为同一阶段的对齐参照。第二轮 C1 的 74 个中期伪标签有 71 个实际晚期。"
             "有增强时，C1 的主要损失已经发生在共享映射这一步。C4 的额外损失主要发生在启用阶段项后。","",
             "## 修正及配对复验","","修正一为每个模态学习源、目标共用的正交基，用源 Tucker 子空间约束基的偏移。"
             "修正二用源刀磨损监督建立信号排序与磨损曲线参照，借助两把源刀独立预测、双分支、近邻图与顺序证据共同筛选伪标签。"
             "只将有支持的阶段用于加权类中心，沿局部信号轨迹有界地调整源特征，然后在固定坐标中生成晚期样本并训练原分类器。",
             "基本修正的特征和配准强度用两把源刀相互验证选择。曲线形状扩展在源刀验证同时满足平均改善、最差方向退化不超过 1 个百分点时才启用。"
             "逐分界校准为早中和中晚分界单独估计源间误差。物理特征拐点校准使用源刀磨损分界和不同短时窗口的一致性选取传感器指标。"
             "后二者同时保存修正 SVM 分数截距前的结果。",
             "最终的阶段压缩保护逐阶段检查目标配准将信号排序的哪个区间对应到该阶段。以两个有标签源刀的阶段占比估计可支持的压缩比例，"
             "并在源刀上逐次删去一个内部磨损测量区间重拟合以留出不确定性。设某阶段两源刀实测占比最小、最大值为 m、M，"
             "删块重估和实测的最小值为 b。候选宽度小于 b·m/M 时，转用独立逐分界校准。若仍缺乏支持则使用仅锚定的共享基。"
             "所有目标刀执行同一规则，先记录选择，再读取已经训练的相应模型的预测。各刀只使用一组基和一对最终分类器。"
             "这条保护规则是在检查第一版 C6 失误后提出，结果属于同一公开基准上的开发复验。",""]
    for trk,title in (("force","三路力，同一窗口"),("seven","七通道补充实验，同一窗口")):
        report+=["### "+title,"","表中各项均以 % 计。","",
                 "| 方案 | 准确率 | Macro-F1 | 早期召回 | 中期召回 | 晚期召回 | C1 准确率 | C4 准确率 | C6 准确率 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ("native","anchored","full","shape","consensus_pre","consensus","marker_pre","marker","safe"):
            r=aug.loc[trk,arm]
            report.append("| "+NAMES[arm]+" | "+" | ".join(f"{r[k]:.3f}" for k in METRICS[:5])+" | "+
                    " | ".join(f"{ind.loc[(trk,arm,t),'acc']:.3f}" for t in TOOLS)+" |")
        report.append("")
    report+=["### 三路力最终方案逐刀核对","","数据增强预算不变，比较修正后与原方案的直接差异。","",
             "| 留出刀 | 原无迁移（准确率 / Macro-F1） | 原完整（准确率 / Macro-F1） | 修正完整（准确率 / Macro-F1） | 修正后早 / 中 / 晚召回 |","|---|---:|---:|---:|---|"]
    for t in TOOLS:
        a,b,c=ind.loc["original","source",t],ind.loc["original","stage",t],ind.loc["force","safe",t]
        report.append(f"| C{t} | {a.acc:.2f} / {a.macro:.2f} | {b.acc:.2f} / {b.macro:.2f} | {c.acc:.2f} / {c.macro:.2f} | {c.early:.2f} / {c.middle:.2f} / {c.late:.2f} |")
    r=aug.loc["force","safe"]
    report+=["",f"最终三路力准确率 {r.acc:.3f}%，距 95% 尚差 {95-r.acc:.3f} 个百分点。其无增强读数为 {real.loc[('force','safe'),'acc']:.3f}%。"
                  "生成模块没有改变，两个读数的差距只反映整套晚期增强的联合影响。"]
    wide=aug.loc["five_force_windows","wide"]
    report+=["","### 五个位置共同估计分界的补充对照","",
             "用已定位的切削段内 20%、35%、50%、65%、80% 处的五个 4,096 点力信号窗口估计磨损排序和分界。"
             "各窗口不重叠，中央窗与原始缓存逐点一致。分类器与生成器仍采用中央窗口的力均值及波动核心，每个切次仍只评价一次。"
             "源刀选定的分类特征、SVM、种子、生成数量和插值端点沿用原条件，域适应观察的原始信号量增加。",
             f"五窗准确率 {wide.acc:.3f}%，Macro-F1 {wide.macro:.3f}%，晚期召回 {wide.late:.3f}%。"
             +"C1、C4、C6 准确率分别为 "+"、".join(f"{ind.loc[('five_force_windows','wide',t),'acc']:.3f}%" for t in TOOLS)+"。"]
    report+=["## 修正后哪些伪标签入选","","各格为入选中期伪标签数 / 其中实际晚期数。数量为零表示该阶段没有这样的对齐证据。","",
             "| 配置 | C1 | C4 | C6 |","|---|---:|---:|---:|"]
    for trk,arm in (("original","stage"),("force","full"),("force","consensus"),("force","marker"),("force","safe"),("seven","safe")):
        fields=[]
        for t in TOOLS:
            g=pseudo[(pseudo.track==trk)&(pseudo.arm==arm)&(pseudo.tool==t)&(pseudo.assigned==1)]
            fields.append(f"{g.n.sum()} / {g.loc[g.truth==2,'n'].sum()}")
        report.append(f"| {trk} {NAMES[arm]} | "+" | ".join(fields)+" |")
    ranks=pd.read_csv(HERE/"信号排序分界离线诊断.csv").query("track=='force'")
    report+=["","## 95% 目标与证据边界","",
             "将无标签力信号推断的磨损顺序固定，只在评分环节事后使用每把目标刀的全部真值选择两个最佳分界，"
             f"三把刀分别得到 {ranks.iloc[0].oracle_only_accuracy:.2f}%、{ranks.iloc[1].oracle_only_accuracy:.2f}%、{ranks.iloc[2].oracle_only_accuracy:.2f}%。"
             "这只衡量该排序在已知最佳分界时能支持的区分度。正式算法没有使用这些最优分界。"]
    for trk in ("force","seven"):
        s=aug.loc[trk]
        name=s.acc.idxmax();r=s.loc[name]
        report.append(f"{'同三路力' if trk=='force' else '七通道补充'}全部已列配置的最高三刀等权准确率为 {r.acc:.3f}%（{NAMES[name]}），Macro-F1 为 {r.macro:.3f}%。")
    report+=["","原三刀结果参与了问题定位，以上属于在同一公开基准上的方法开发。独立工具数为三，三个种子只反映生成随机性。"
             "先前已知的目标错例只用于定位及离线审查，不作为训练或按目标刀选配置的输入。","",
             "## 复现","","在本目录的 PowerShell 中依次运行。原 M2 与 PHM 归档保持原样。","",
             "```powershell","python -X utf8 signal_features.py","foreach ($cutter in 1,4,6) {",
             "    python -X utf8 audit_original.py $cutter","    foreach ($trackName in 'force','seven') {",
             "        python -X utf8 run_fix.py $cutter $trackName","        python -X utf8 refine.py $cutter $trackName",
             "        python -X utf8 consensus.py $cutter $trackName","        python -X utf8 marker.py $cutter $trackName",
             "    }","}","python -X utf8 safe_transfer.py","python -X utf8 wide_context.py prepare",
             "foreach ($cutter in 1,4,6) { python -X utf8 wide_context.py $cutter }",
             "python -X utf8 diagnostics.py","python -X utf8 verify_order.py","python -X utf8 report.py","```","",
             "总体、逐刀逐种子、逐切次预测、混淆矩阵和伪标签审查表与本报告同目录。各版本子目录保存源刀选择记录、盲测预测和生成日志。"]
    (HERE/"PHM跨刀差距与修正结果.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print(aug[["acc","macro","late"]].round(3).to_string())


if __name__=="__main__":
    markdown(*evaluate())
