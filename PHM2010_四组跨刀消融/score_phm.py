# -*- coding: utf-8 -*-
"""Score frozen whole-cutter predictions, cross-check the M2 metrics, and write the report."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from phm_four import CACHE, HERE, TOOLS, four, provenance, sha

ARMS = four.ARMS
LABELS = dict(mean="① 仅三向平均力",tucker="② 加源刀 Tucker 分支",
              generated="③ 再加晚期插值与两阶段 GAN",full="④ 再加共享张量迁移与阶段对齐")
MEASURES = ["acc","macro","early","middle","late","late_precision","late_f1"]
STAGES = ["早","中","晚"]


def csv(table, path):
    table.to_csv(HERE/path,index=False,encoding="utf-8-sig",float_format="%.9f")


def calc(truth,pred):
    cm = confusion_matrix(truth,pred,labels=[0,1,2])
    d = four.metrics(truth,pred)
    np.testing.assert_allclose([d["acc"],d["macro"]],
                               [accuracy_score(truth,pred)*100,f1_score(truth,pred,labels=[0,1,2],average="macro")*100])
    np.testing.assert_allclose(cm.diagonal()/cm.sum(axis=1)*100,[d["early"],d["middle"],d["late"]])
    d["late_precision"] = 100*cm[2,2]/max(int(cm[:,2].sum()),1)
    return d,cm


def score():
    meta = pd.read_csv(CACHE/"cuts.csv")
    inputs = json.loads((CACHE/"inputs.json").read_text(encoding="utf-8"))
    assert all(sha(CACHE/k)==v for k,v in inputs["outputs"].items())
    curves = json.loads((CACHE/"turnpoints.json").read_text(encoding="utf-8"))
    current = provenance()
    details, files, changes, cms, folds, pseudo = [],[],[],[],[],[]
    for held in TOOLS:
        out = HERE/"results"/f"C{held}"
        info = json.loads((out/"fold.json").read_text(encoding="utf-8"))
        assert info["signature"] == current
        cfg = info["lock"]
        tr,te = np.flatnonzero(meta.tool!=held),np.flatnonzero(meta.tool==held)
        target,src = meta.iloc[te],meta.iloc[tr]
        truth = target.stage_code.to_numpy()
        assert set(src.tool) == set(info["sources"]) and held not in set(info["sources"])
        assert set(target.sha256).isdisjoint(src.sha256)
        for trace in info["pseudo"]:
            ids = np.array(trace["ids"],dtype=int)
            assert len(ids)==len(np.unique(ids)) and ((ids>=0)&(ids<len(truth))).all()
            matrix = confusion_matrix(truth[ids],trace["labels"],labels=[0,1,2])
            pseudo.extend(dict(held=held,round=trace["round"],truth=i,pseudo_label=j,count=matrix[i,j])
                          for i in range(3) for j in range(3))
        with np.load(out/"plan.npz") as plan:
            np.testing.assert_array_equal(plan["tr"],tr)
            np.testing.assert_array_equal(plan["te"],te)
            a,b = meta.iloc[plan["left"]],meta.iloc[plan["right"]]
            for part in (a,b):
                assert np.isin(part.signal_row,tr).all() and (part.stage_code==2).all()
                np.testing.assert_array_equal(part.tool,plan["donor"])
            tau = plan["cut_position"]
            assert ((a.run.to_numpy()<tau)&(tau<b.run.to_numpy())).all()
            assert np.all((plan["wear_fraction"]>0)&(plan["wear_fraction"]<1))
            assert (plan["cond"][:,:2]==0).all()
            n = len(tau)
            assert n == (int((src.stage_code==2).sum())+1)//2
        counts = np.bincount(truth,minlength=3)
        rank = info["rank"]
        folds.append(dict(held=held,donors="/".join(f"C{t}" for t in info["sources"]),
                          real_train=len(tr),real_test=len(te),early=counts[0],middle=counts[1],late=counts[2],
                          real_late_source=int((src.stage_code==2).sum()),added_late=n,rank="×".join(map(str,rank)),
                          weight=cfg["weight"],band=cfg["band"],quorum=cfg["quorum"],**{
                          f"{branch}_{k}":info["keys"][i][j] for i,branch in enumerate(("mean","core"))
                          for j,k in enumerate(("C","gamma"))}))
        repeat = {}
        for seed in four.SEEDS:
            path = out/f"seed_{seed}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            assert sha(path) == receipt["sha256"] and receipt["signature"] == info["signature"]
            with np.load(path) as z:
                np.testing.assert_array_equal(z["tr"],tr)
                np.testing.assert_array_equal(z["te"],te)
                for arm in ("full","generated"):
                    assert z[f"{arm}_core"].shape == (n,np.prod(rank))
                    assert z[f"{arm}_anchor"].shape == (n,3+np.prod(rank))
                    assert z[f"{arm}_spectrum"].shape == (n,59)
                    assert all(np.isfinite(z[f"{arm}_{k}"]).all() for k in ("anchor","core","spectrum"))
                row = target[["file","tool","run","stage_code"]].rename(columns={"stage_code":"true_stage"}).copy()
                row["seed"] = seed
                for rule in ("common","plain"):
                    for arm in ARMS:
                        key = f"{arm}_{rule}"
                        pred = z[key]
                        assert pred.shape==(315,) and np.isin(pred,[0,1,2]).all()
                        if arm in ("mean","tucker"):
                            np.testing.assert_array_equal(repeat.setdefault(key,pred.copy()),pred)
                        d,cm = calc(truth,pred)
                        row[key] = pred
                        details.append(dict(held=held,seed=seed,rule=rule,arm=arm,**d))
                        cms.extend(dict(held=held,seed=seed,rule=rule,arm=arm,truth=i,predicted=j,count=cm[i,j])
                                   for i in range(3) for j in range(3))
                    for a,b in zip(ARMS,ARMS[1:]):
                        pa,pb = z[f"{a}_{rule}"],z[f"{b}_{rule}"]
                        fix = int(((pa!=truth)&(pb==truth)).sum())
                        hurt = int(((pa==truth)&(pb!=truth)).sum())
                        assert fix-hurt == (pb==truth).sum()-(pa==truth).sum()
                        changes.append(dict(held=held,seed=seed,rule=rule,before=a,after=b,corrected=fix,
                            newly_wrong=hurt,net=fix-hurt,changed=int((pa!=pb).sum())))
                files.append(row)
    per = pd.DataFrame(details)
    assert len(per) == 3*3*2*4
    cuts = pd.concat(files,ignore_index=True)
    assert len(cuts)==2835 and not cuts.duplicated(["file","seed"]).any()
    pertool = per.groupby(["rule","arm","held"],sort=False,as_index=False)[MEASURES].mean()
    overall = pertool.groupby(["rule","arm"],sort=False,as_index=False)[MEASURES].mean()
    byseed = per.groupby(["rule","arm","seed"],sort=False,as_index=False)[MEASURES].mean()
    check = byseed.groupby(["rule","arm"])[MEASURES].mean().sort_index()
    np.testing.assert_allclose(check,overall.set_index(["rule","arm"]).sort_index()[MEASURES])
    changes = pd.DataFrame(changes)
    folds = pd.DataFrame(folds)
    for table, path in [(overall,"四组总体指标.csv"),(pertool,"逐刀指标.csv"),(per,"逐刀逐种子.csv"),
                        (byseed,"三刀等权逐种子.csv"),(pd.DataFrame(cms),"混淆矩阵.csv"),
                        (changes,"相邻组配对改判.csv"),(folds,"每折设置.csv"),(pd.DataFrame(pseudo),"伪标签离线核验.csv"),
                        (cuts,"逐切次预测.csv.gz")]:
        csv(table,path)

    lines = ["# PHM 2010 整刀留出实验","",
      ("沿用 M2 最终四组递进消融。数据来自本地 PHM10_train.zip 公开带标签的 C1、C4、C6，逐文件比对了压缩包校验值。"
       "每折用两把源刀的全部 630 个实测切次训练，留出一整把刀的 315 个切次评估。阶段真值为三刀刃磨损宽度的均值按各刀自身双拐点分级。"
       "测量对应每次切削结束时。目标刀阶段、磨损值和切次序号仅用于构建评价真值、索引和离线核验。"
       "比赛原始任务为寿命估计，本次三阶段标签由实验协议构建。"
       "[PHM Society 官方数据说明](https://phmsociety.org/phm_competition/2010-phm-society-conference-data-challenge/)"),"",
      "## 四组主要结果","","单位为 %。先在同一把刀内等权平均三个生成种子，再等权平均三把刀。Macro-F1 先在每个留出折内计算。各组沿用相同的 M2 早中期判决规则；源刀互验可将近邻修正规则关闭。直接取最大类别得分的读法见下文。","",
      "| 组别 | 准确率 | Macro-F1 | 早期召回 | 中期召回 | 晚期召回 | 晚期精确率 |","|---|---:|---:|---:|---:|---:|---:|"]
    base = overall[overall.rule=="common"].set_index("arm")
    for arm in ARMS:
        d=base.loc[arm]
        lines.append(f"| {LABELS[arm]} | {d.acc:.3f} | {d.macro:.3f} | {d.early:.3f} | {d.middle:.3f} | {d.late:.3f} | {d.late_precision:.3f} |")
    lines+=["","## 相邻增量与逐刀表现","","各增量均为百分点。","",
        "| 变化 | 准确率 | Macro-F1 | 早期召回 | 中期召回 | 晚期召回 |","|---|---:|---:|---:|---:|---:|"]
    for a,b in zip(ARMS,ARMS[1:]):
        d=base.loc[b,MEASURES]-base.loc[a,MEASURES]
        lines.append(f"| {LABELS[a][0]} → {LABELS[b][0]} | {d.acc:+.3f} | {d.macro:+.3f} | {d.early:+.3f} | {d.middle:+.3f} | {d.late:+.3f} |")
    lines+=["","逐刀表各格为准确率 / Macro-F1（%）。","",
       "| 留出刀 | ① 仅三均值 | ② 加 Tucker | ③ 加晚期增强 | ④ 完整方案 |","|---|---:|---:|---:|---:|"]
    tt=pertool[pertool.rule=="common"].set_index(["held","arm"])
    for held in TOOLS:
        row=[tt.loc[held,arm] for arm in ARMS]
        lines.append(f"| C{held} | "+" | ".join(f"{v.acc:.3f} / {v.macro:.3f}" for v in row)+" |")
    lines+=["","逐刀配对改判按三个种子取平均。每格分别给出纠正数和新增误判数，单位为实测切次。","",
            "| 留出刀 | ① → ② | ② → ③ | ③ → ④ |","|---|---:|---:|---:|"]
    matrix=changes[changes.rule=="common"].groupby(["held","after"])[["corrected","newly_wrong"]].mean()
    for held in TOOLS:
        cells=[matrix.loc[held,a] for a in ARMS[1:]]
        lines.append(f"| C{held} | "+" | ".join(f"{v.corrected:.2f} / {v.newly_wrong:.2f}" for v in cells)+" |")
    lines+=["","## 目标刀伪标签的离线核验","",
            "对阶段对齐期间保存的两轮伪标签，在全部预测冻结后查验目标真值。下列计数只针对第二轮被选中的切次。","",
            "| 留出刀 | 选中数 | 标对数 | 标为中期数 | 其中实际晚期 |","|---|---:|---:|---:|---:|"]
    audit=pd.DataFrame(pseudo)
    for held in TOOLS:
        q=audit[(audit.held==held)&(audit["round"]==2)].pivot(index="truth",columns="pseudo_label",values="count").to_numpy()
        lines.append(f"| C{held} | {q.sum()} | {q.trace()} | {q[:,1].sum()} | {q[2,1]} |")
    deltas=byseed[(byseed.rule=="common")].pivot(index="seed",columns="arm",values="acc")
    delta=deltas["generated"]-deltas["tucker"]
    lines+=["",f"② → ③ 的三刀平均准确率变化按种子分别为 {delta[42]:+.3f}、{delta[2026]:+.3f}、{delta[3407]:+.3f} 个百分点。"
            "四组比较能估计整套晚期增强的联合增量。区分插值与两阶段 GAN 各自的贡献，需要相同生成预算下的独立对照。"]
    lines+=["","## 数据分级与折间设置","","拐点按每把刀三刀刃平均磨损量随切次的变化独立拟合。沿用 M2 的连续三段线性拟合（候选拐点间隔为 4 切次，每段至少 40 切次）。分级采用两个拐点处的实测磨损宽度。方向为早、中、晚，对应标签 0、1、2。","",
       "| 留出刀 | 拐点切次 | 分界磨损（µm） | 测试早 / 中 / 晚 | 源刀 | 源刀晚期 | 每种子新增晚期 | 秩 | 核心权重 | 近邻带宽 / 票数 |",
       "|---|---|---|---|---|---:|---:|---|---:|---|"]
    for r in folds.itertuples():
        c=curves[str(r.held)]
        lines.append(f"| C{r.held} | {' / '.join(str(int(v)) for v in c['cut_knots'])} | {' / '.join(f'{v:.2f}' for v in c['wear_knots_um'])} | {r.early} / {r.middle} / {r.late} | {r.donors} | {r.real_late_source} | {r.added_late} | {r.rank} | {r.weight:.2f} | {r.band:g} / {r.quorum} |")
    counts=np.bincount(meta.stage_code,minlength=3)
    lines+=["",f"全库早期 {counts[0]} 次、中期 {counts[1]} 次、晚期 {counts[2]} 次，晚期占 {100*counts[2]/len(meta):.2f}%。本轮保留全量分布，按既定方案只增强晚期。对严重磨损样本稀缺场景的结论需要另设源刀晚期稀缺程度。"]
    lines+=["","## 与 M2 共用的设置及 PHM 的适配","","- 用三通道力信号。PHM 缺少 M2 的位置和进给轨迹，逐文件用三轴力的块均方根和中值平滑寻找持续切削段，取最长候选段的中央 8,192 个原始点。原始采样率 50 kHz，带保护区做 2 倍抗混叠降采样，得到与 M2 同为 25 kHz 的 4,096 点，时长 0.16384 s。没有引入振动或声发射通道。",
       "- 每个切次保留三向带符号均值及去均值后的 3×66×8 波动张量。仅在两把源刀之间双向验证，按 M2 原网格选 SVM、Tucker 秩、融合权重以及近邻规则。所有折均独立从头训练。",
       "- ③ 和 ④ 仅增强晚期，新增量为两把源刀真实晚期总数的一半向上取整。晚期经验磨损函数以切次为进度，速率单位为 µm/切次；两个缺失的逐切次工况输入在标准化后恒为零。沿用串联两阶段条件 WGAN-GP、单调约束、源刀窄带谱联合修正和分类边界保护。两组每折使用完全相同的实测端点、插值位置、合成数量和生成种子 42、2026、3407。",
       "- ① 至 ③ 使用源刀拟合的特征变换。④ 使用整把目标刀的无标签特征做共享张量迁移与阶段约束对齐，在冻结的共享基中生成样本。这是批量无监督域适应，评估标签仅用于离线评分。",
       "- 原始压缩包中 C4 第 1、2 切次信号文件逐字节相同，两行磨损记录分别保留。它们始终同属一个折的同一侧。全部 945 次均通过校验，跨刀没有相同文件哈希。独立评估单位为三把刀，三个生成种子共享同一批实测切次。","",
       "## 直接取分类得分最大值","","以下为去掉共同早中期判决的备查读数，单位为 %。","",
       "| 组别 | 准确率 | Macro-F1 |","|---|---:|---:|"]
    plain=overall[overall.rule=="plain"].set_index("arm")
    for arm in ARMS:
        d=plain.loc[arm]
        lines.append(f"| {LABELS[arm]} | {d.acc:.3f} | {d.macro:.3f} |")
    lines+=["","## 复现与核验","","从本目录运行以下命令。前两步完成后再评分。","",
            "```powershell","python -X utf8 prepare_phm.py","python -X utf8 phm_four.py 1 4 6",
            "python -X utf8 score_phm.py","```","",
            "逐切次预测、逐刀和逐种子指标、混淆矩阵及相邻组改判与本报告同目录。results/C*/ 下保存源刀选参、生成端点、预测、训练日志和校验哈希；prepared/ 下保留逐切次信号哈希、原始切片索引、标签和离线特征。"]
    (HERE/"PHM2010四组消融结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(base[MEASURES].round(4).to_string())
    print(tt[["acc","macro","early","middle","late"]].round(3).to_string())
    print(folds.to_string(index=False))


if __name__ == "__main__":
    score()
