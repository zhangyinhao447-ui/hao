"""Offline diagnostics, released only after every model has sealed its predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import HERE, OLD, PRIOR, SEEDS, TOOLS, load, dump, sha

METHODS={
    'previous':'上一版完整方案', 'structured':'分齿力信号与双分界回归',
    'calibrated':'相对力响应与磨损曲线标定','absolute':'保留幅值的磨损量与磨损速率标定',
    'emissions':'磨损监督 Tucker 基与分阶段信号分布','pulse':'逐齿波形的连续磨损回归',
    'history':'分齿载荷与单刃磨损历程迁移','ordinal_guard':'原分类器的有序判决校准',
    'metric':'按转间波动修正分界，源刀互验控制启用','local':'跨源刀筛选局部卷积响应与阶段分布对齐',
    'prevalence':'从无标签特征分布估计新刀的阶段占比',
    'force_control':'源刀磨损监督下的力信号子空间与回归',
    'contact':'刀齿通过时的接触分量与峰值分量反演',
    'dynamics':'基于局部变化速率的有序阶段判别',
    'paired':'按同一切次两组实测转动周期的一致性学习共享 Tucker 基',
    'guarded_paired':'实测周期一致性 Tucker，由两把源刀互验决定是否启用',
    'transition':'在相同共享核心上判断两次实测切削之间是否跨越阶段分界',
    'independent':'阶段对齐前提取分界证据，分开校准两处分界的权重',
    'increments':'用实测切次对的光学磨损增量联合估计两个分界',
    'blade_rates':'由源刀互验决定是否增加各刃独立的磨损增量监督',
    'phase_validation':'在目标刀上跨转动周期和信号排序区间验证三段响应模型',
    'profiles_v2':'对两处分界分别校正传感器证据，由源刀互验误差决定修正范围',
    'extrapolation':'由源刀各刃响应的时间差与实测分界差学习新刀的分界外推',
    'sensor_inverse':'用源刀标定磨损到传感器的非线性响应，反推新刀的两处分界',
    'relative_wear':'由源刀学习传感器到相对磨损程度的映射，用相对磨损阈值辅助新刀识别',
    'conditional_force':'以整体载荷为条件剔除可解释的频谱变化，用剩余变化定位分界'}


def save(frame,path):frame.to_csv(HERE/path,index=False,encoding='utf-8-sig',float_format='%.10g')


def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]]


def audit():
    checks=load(HERE/'复算核验.json');assert checks['records_sha256']==sha(HERE/'逐切次预测.csv.gz')
    frame=pd.read_csv(HERE/'逐切次预测.csv.gz',dtype={'seed':str});frame['hit']=frame.pred.eq(frame.truth)
    part=frame[frame.method.isin(METHODS)&(frame.variant=='full')&(frame.seed!='real')].copy()
    assert len(part)==len(METHODS)*2835
    # Hindsight upper bound only on choosing among the specified hard predictions for this cut.
    grouped=part.groupby(['tool','cut','seed']);common=grouped.agg(truth=('truth','first'),possible=('hit','max'),models=('method','nunique')).reset_index();assert (common.models==len(METHODS)).all()
    save(common.loc[~common.possible].drop(columns='possible'),'所有完整候选共同误判.csv')
    byknife=common.groupby('tool').possible.mean();bytool=part.groupby(['tool','method']).hit.mean().groupby('tool').max()
    permanent=common.groupby(['tool','cut']).possible.any();uni=np.array([int((~permanent.loc[t]).sum()) for t in TOOLS])
    summary=common.groupby(['tool','truth']).possible.agg(['size','sum']).reset_index();summary['common_wrong']=summary['size']-summary['sum'];save(summary,'共同误判按刀和阶段.csv')
    bounds=pd.read_csv(HERE/'分界证据.csv');order=bounds[bounds.method=='absolute'].sort_values('tool');upper=order.oracle_order_accuracy.mean()
    # Two stage assignments at nearly the same measured VB are a property of the fixed label definition.
    truth=pd.read_csv(PRIOR/'prepared/cuts.csv',usecols=['tool','run','wear','stage_code','signal_row']);examples=[]
    for microns in (90.,105.):
        for t,g in truth.groupby('tool'):
            rec=g.loc[(g.wear-microns).abs().idxmin()];examples.append(dict(reference_um=microns,tool=int(t),cut=int(rec.run),wear_um=rec.wear,stage=int(rec.stage_code)))
    examples=pd.DataFrame(examples);save(examples,'相近实测磨损量实例.csv')
    detail=pd.read_csv(HERE/'逐刀种子均值.csv');overall=pd.read_csv(HERE/'总体结果.csv');m=overall[(overall.training=='generated')&(overall.variant=='full')].set_index('method')
    real=overall[(overall.training=='real')&(overall.variant=='full')].set_index('method');c=detail[(detail.training=='generated')&(detail.variant=='full')].pivot(index='method',columns='tool',values='acc')
    mu_diagnostic=[]
    for t in TOOLS:
        root=HERE/f'pulse/C{t}'
        with np.load(root/'pred.npz') as z:
            obs=truth.set_index('signal_row').loc[z['test'],'wear'].to_numpy();estimate=z['flutes_um_100'].mean(1)
            mu_diagnostic.append(dict(tool=t,absolute_MAE_um=np.mean(abs(estimate-obs)),within_tool_correlation=np.corrcoef(estimate,obs)[0,1],estimated_min=float(estimate.min()),estimated_max=float(estimate.max()),measured_min=float(obs.min()),measured_max=float(obs.max())))
    save(pd.DataFrame(mu_diagnostic),'波形回归磨损量离线误差.csv')
    # Source-only, matched-representation change in the contribution of late generation.
    delta=(m.loc[list(METHODS),'acc']-real.loc[list(METHODS),'acc']);scorecard=[]
    for name,cn in METHODS.items():
        scorecard.append([cn,*[f'{c.loc[name,t]:.3f}' for t in TOOLS],f'{m.loc[name,"acc"]:.3f}',f'{m.loc[name,"macro"]:.3f}',f'{delta[name]:+.3f}'])
    best=max(METHODS,key=lambda k:m.loc[k,'acc']);valid=checks['by_method'][best];correct=valid['correct'];needed=checks['minimum_correct'];gap=needed-correct
    count=int((~common.possible).sum());oracle=100*common.possible.mean();best_single_cutter=100*bytool.mean()
    strict=part[part.method==best].copy();strict['correct']=strict.hit.astype(int);valid_by_seed=strict.groupby(['tool','seed'],as_index=False).agg(correct=('correct','sum'),cuts=('cut','nunique'))
    save(valid_by_seed,'保留完整方案九格复算.csv');assert valid_by_seed.correct.sum()==correct and (valid_by_seed.cuts==315).all()
    all_rows=[]
    for name in METHODS:
        pred=frame[(frame.variant=='full')&(frame.method==name)];obs=pred[pred.seed=='real'].set_index(['tool','cut']).pred
        g=pred[pred.seed!='real'].copy();g['base']=obs.reindex(pd.MultiIndex.from_frame(g[['tool','cut']])).to_numpy();all_rows.append(dict(method=name,changed=int((g.pred!=g.base).sum()),corrected=int(((g.pred==g.truth)&(g.base!=g.truth)).sum()),spoiled=int(((g.pred!=g.truth)&(g.base==g.truth)).sum())))
    save(pd.DataFrame(all_rows),'增强配对改判.csv')
    prior_cm=pd.read_csv(HERE/'混淆计数.csv',dtype={'seed':str});ct=prior_cm[(prior_cm.method=='previous')&(prior_cm.variant=='full')&(prior_cm.seed!='real')&(prior_cm.tool==4)]
    og=load(OLD/'safe/force/C4/lock.json');phase=load(OLD/'revised/force/C4/trace.json')['full']['bounds'];assert og['selected']=='registered'
    a=order.set_index('tool').loc[4];rec=float(ct['0_to_1'].mean());ml=float(ct['1_to_2'].mean());neg=list(common.loc[~common.possible,'tool'].value_counts().sort_index().items())
    lines=['# PHM 2010 跨刀磨损识别复验','',f'**{METHODS[best]}**在本轮比较中取得最高的三刀等权准确率 **{valid["accuracy"]:.3f}%**，Macro-F1 为 **{m.loc[best,"macro"]:.3f}%**。95% 要求 2,835 个种子与切次组合中至少判对 {needed:,} 个，目前判对 {correct:,} 个，还差 {gap} 个。',
        '', '## 配对结果','',*table(['方案','C1 准确率','C4 准确率','C6 准确率','三刀准确率','三刀 Macro-F1','晚期增强相对同版无增强 Δ 准确率'],scorecard),'',
        '除最后一列为百分点，其余为百分数。每把刀先对生成种子 42、2026、3407 等权，再对刀等权。每个切次来自一个中央稳态窗口，同一个切次在三个种子下重复评价。',
        '', '## 同输入和复算条件','',
        '每把刀 315 个切次。每折两把完整源刀提供 630 个带标签切次，第三把刀仅提供未标注的同一中央 4,096 点三轴力信号，特征采样率 25 kHz。早、中、晚标签沿用每把刀三刃平均后刀面磨损曲线的两处分界。目标切次号、测得的磨损量和各阶段占比均未进入推断。',
        '', '源刀按真实阶段选晚期端点，插值位置和来源逐项核对。两阶段 WGAN-GP、单调约束和原来的边界保护均保留。按 C1、C4、C6 留出，每折每个种子的生成数分别是 109、143、129。用源刀互验选参，预测与选择记录封存后统一读取测试真值。',
        '', '原判别器核验将目标记录随机打乱，再按信号特征做匿名排序，重新拟合原共享基和分类器并重训三个生成种子。三折的有增强和无增强预测与旧归档逐项相同。每个新候选的九格准确率已从逐切次导出文件独立复算。',
        '', '## 分界误差及共同误判','',
        f'C4 的真实阶段数为 116、104、95。上一版根据目标信号估出的两道分界位于排序的 {phase[0]*100:.1f}% 和 {phase[1]*100:.1f}%。同一信号排序在评分时用真实阶段寻找最优分界，位置为 {a.oracle_lower*100:.1f}% 和 {a.oracle_upper*100:.1f}%，能判对 {a.oracle_order_accuracy:.3f}%。相差约 {round(315*(a.oracle_lower-phase[0]))} 和 {round(315*(a.oracle_upper-phase[1]))} 个排序位置。上一版每个种子平均将 {rec:.2f} 个早期切次判为中期、{ml:.2f} 个中期切次判为晚期。',
        '', f'对三把刀分别事后选最优分界，旧力信号排序的平均可分准确率为 {upper:.3f}%。这项诊断使用了测试标签。正式实验需要仅凭源刀学会为新刀定位分界。',
        '',*table(['实测量附近','C1','C4','C6'],[[f'{int(microns)} µm',*[f'切次 {int(z.cut)}，{z.wear_um:.2f} µm，{("早期","中期","晚期")[int(z.stage)]}' for z in sub.itertuples()]] for microns,sub in examples.groupby('reference_um')]),
        '', '同一磨损量在不同刀上可能对应不同阶段。完整寿命曲线的形状决定这两个分界。只缩小逐切次磨损量的回归误差，仍可能把某一刀的转折提前或推迟。',
        '', f'对上表 {len(METHODS)} 个完整输出，事后逐切次、逐种子挑一个判对的模型，最高为 {oracle:.3f}%。仍有 {count} 个切次与种子的组合在全部候选中均被判错。逐刀事后只选一个完整模型时，最高为 {best_single_cutter:.3f}%。这两个上界均仅限上表既有离散输出。连续分数可以融合出新的判决。',
    '',*table(['测试刀','至少一种完整输出答对的比例','三个种子下所有方法均错的去重切次数'],[[f'C{t}',f'{100*byknife[t]:.3f}%',int(n)] for t,n in zip(TOOLS,uni)]),
        '', '## 具体改动及证据','',
        '1. 对齐同一窗口内各主轴转动周期，测量三个刀齿载荷、方向及同步波形。用两把源刀的实测磨损学习候选分界对的拟合程度，另比较相对响应、绝对幅值、磨损速率及整条连续响应曲线的标定。',
        '2. 在共享 Tucker 基中加入源刀磨损量、单刃宽度、变化率和阶段监督。通过阶段发射分布同时估计目标特征偏移与阶段宽度。该法提高了 C4 单折表现，三刀均值见上表。',
        '3. 用同一切次的奇偶转构成两组实测波形，拟合三条无固定刃序的磨损宽度及平均曲线弯曲程度。还检验了从单刃载荷历程迁移单刃磨损曲线的做法。刃序配准仅使用源刀磨损。',
        '4. 在原框架上只更新最终判别，分别检验从源刀互验校准有序分数，以及用转间散布估计力轨迹变化量。后者的修正未通过三个源刀互验门槛，三个测试折均回到原输出。未启用前的提案也保存了逐切次预测。',
        '5. 用多种时间尺度的局部卷积响应直接识别阶段。在源刀筛选 65 个描述量，与局部均值组成 3×66×8 张量。以源刀互验准确率为首要指标重选核 SVM 参数、融合权重和阶段对齐方式。目标阶段占比由无标签数据估计。',
        '6. 在每个源刀互验方向用 61 组已知阶段占比的实测特征集合校准分布匹配。源刀记录只在校准时重新加权。正式目标输入为一整把刀的一组无标签特征，估出的占比用于阶段对齐。',
        '7. 将同一窗口内各刀齿通过时的力波形拟合为基线、宽接触分量和局部峰值分量。用两把源刀的实测磨损拟合这些分量随磨损的响应，再用目标刀经信号排序的分量反推相对磨损曲线。波形系数是信号描述量，实际切屑厚度与接触角未经测量。',
        '8. 在两种邻域尺度上估计信号的一阶变化、二阶变化和局部残差，训练三个阶段的判别模型。与原双分支连续得分联合推断两个有序分界。用源刀互验选择是否启用、证据来源和强度。各个生成种子沿用已重新训练核验的同一批晚期特征。',
        '9. 同一切次的奇数转和偶数转分别构造 3×66×8 张量。在共享投影中惩罚两组实测周期的差异，同时保留跨源刀的阶段差异。只用源刀上的成对实测坐标把核心配准到原空间。主分支的源、目标三均值坐标逐项与旧版相同。在新核心坐标中重新训练三个晚期生成种子。',
        '10. 在相同共享核心上，用源刀已知标签监督两条真实记录是否跨越早中或中晚分界。仅按信号排序选取记录，以时间尺度相同的阶段内实测对作负例。对目标的所有无标签记录联合推断分界，两把源刀互验控制其与原 SVM 得分的相对权重。',
        '11. 另取尚未做阶段对齐的两组周期张量，估计分界证据。比较保留局部水平的特征与仅有邻域变化的特征，给早中和中晚分界设置独立的权重。源刀互验决定两处是否使用这些信息。',
        '12. 在相同切次对上回归源刀的实测磨损增量。对目标刀所有记录对预测的增量，联合拟合连续三段的斜率及分界，再与原分类器得分组合。',
        '13. 为源刀的三条实测刃宽曲线和三条刀齿力轨迹估计六种对应关系的权重，按整刀共用的磨损量尺度预测各刃增量。只用源刀互验决定是否叠加这项监督。',
        '14. 在没有目标阶段标签的情况下，分别以奇数转和偶数转预测对方的实测响应，并交替留出信号排序上的相邻切次块。单独为每把刀拟合早、中、晚三段的响应幅值，用跨块误差为候选分界打分，再由源刀互验决定判别权重。',
        '15. 在上述跨块曲线证据中分别计算早中、中晚分界的支持程度，用一把源刀预测另一把时的实际定位误差作修正容差。该方法允许两个分界独立移动。',
        '16. 用源刀各刃、两刃及整刀的实测曲线，学习传感器响应进程变化与光学分界位置的关系。以源刀互验选择外推系数，目标刀只传入力信号。',
        '17. 从源刀光学磨损量拟合各传感器特征随磨损变化的非线性响应。对目标刀每种三段磨损轨迹，用这些响应预测奇偶转实测特征，并评价幅值走势与曲率的一致性。新刀两处分界可以超出源刀范围。',
        '18. 以各刀寿命内实测磨损范围为单位，用两把源刀的光学测量校准传感器对相对磨损量的响应。在源刀间验证相对磨损值和各分界附近传感器响应的定位误差，再用该误差限制对新刀两个分界的修正。目标刀只提供原力信号。',
        '', '三把刀是三个独立的评价对象。本轮沿用已经反复诊断的公开基准，属于开发复验。结果支持定位现有模型的系统性误差，无法据此给出所有力信号方法的性能上限。',
        '', '## 复现文件','',
        '`score.py` 核对训练结果哈希和生成预算，然后输出逐种子、逐切次成绩。`audit_results.py` 从导出文件计算共同误判和磨损量实例。`复算核验.json` 记录各方法的正确数、样本数和 95% 判定。各方法目录含源刀选择、目标盲预测和训练记录。']
    from check_transport import inspect
    inspect()
    condition=pd.read_csv(HERE/'类条件特征分布离线检查.csv');actual=condition[(condition.tool==4)&(condition.target_stage==0)]
    intervals=pd.read_csv(HERE/'持续共同误判区间.csv').query('tool==4').sort_values('n',ascending=False).head(2)
    insert=lines.index('## 具体改动及证据')
    lines[insert:insert]=['C4 的共同误判集中在连续区间。'+'，'.join([f'第 {int(z.first_cut)} 至 {int(z.last_cut)} 次包含 {int(z.n)} 个实测{("早期","中期","晚期")[int(z.stage)]}切次' for z in intervals.itertuples()])+'。这些切次在三个种子下均被全部候选误判。切次号只用于这项事后定位。','',
        '另对阶段占比估计的前提做了离线检查。将两把源刀各阶段的特征分布按 C4 的真实占比混合，再和 C4 整体分布比较。按三均值、主轴阶次、分齿力形状三个视图，均值嵌入距离分别为 '+ '、'.join(f'{r.true_prior_residual:.3f}' for r in actual.itertuples())+'。同一把 C4 刀分阶段取交错实测块、保持同样占比，距离分别为 '+'、'.join(f'{r.target_split_reference:.3f}' for r in actual.itertuples())+'。给定真实阶段占比后仍有跨刀特征差异，这也说明只按类别占比修正存在局限。','']
    from label_sensitivity import compare
    sensitivity=compare();ten=sensitivity[sensitivity.min_changed_percent==10]
    insert=lines.index('## 具体改动及证据');lines[insert:insert]=['## 阶段标注对分界位置有多敏感','',
        '只在离线诊断中，用原分段线性模型、原候选网格和真实光学磨损量复算两处分界，三刀均与归档一致。然后在各段斜率为正、至少 10% 切次会改判的其他分界组合中，找出对同一条实测曲线拟合误差最小的一组。阶段阈值均取对应切次的实测磨损量。','',
        *table(['刀具','原最优拟合 RMSE（µm）','替代分界（切次）','替代拟合 RMSE（µm）','RMSE 增量（µm）','发生阶段变化的切次'],[[f'C{z.tool}',f'{z.best_fit_rmse_um:.3f}',f'{int(z.lower_cut)}、{int(z.upper_cut)}',f'{z.rmse_um:.3f}',f'{z.rmse_increase_um:.3f}',f'{int(z.changed)} / 315'] for z in ten.itertuples()]),'',
        '替代分界只衡量拟合误差与分类目标的关系。所有正式评分仍使用原阶段标签。','']
    insert=lines.index('## 复现文件')
    control='force_control';extra='privileged';supervision=[]
    for k,description in ((control,'源刀力信号与实测磨损'),(extra,'再加入源刀三路振动及一路声发射监督')):
        supervision.append([description,*[f'{c.loc[k,t]:.3f}' for t in TOOLS],f'{m.loc[k,"acc"]:.3f}',f'{m.loc[k,"macro"]:.3f}'])
    lines[insert:insert]=['## 补充对照：仅训练时使用额外传感器','',
        '两组使用同一力信号学生模型、域对齐流程和晚期增强预算。补充组的教师只读取两把源刀的振动和声发射。教师交叉预测提供连续磨损与阶段监督，再从力信号拟合。三个测试折仅输入三轴力。封存记录逐项核对了参与额外传感器监督的 630 个实测切次。','',
        *table(['训练输入','C1 准确率','C4 准确率','C6 准确率','三刀准确率','三刀 Macro-F1'],supervision),'',
        f'增加源刀传感器后，三刀准确率相对匹配力信号对照变化 {m.loc[extra,"acc"]-m.loc[control,"acc"]:+.3f} 个百分点。训练信息发生变化，此项单列。','']
    channel_test=[]
    for model_name,desc in [('conditional_force','同窗三向力'),('conditional_multisensor','同窗三向力、三向振动、声发射')]:
        channel_test.append([desc,*[f'{c.loc[model_name,t]:.3f}' for t in TOOLS],f'{m.loc[model_name,"acc"]:.3f}',f'{m.loc[model_name,"macro"]:.3f}'])
    lines[insert:insert]=['## 补充对照：同一时段的独立传感器能否纠正分界','',
        '在每把刀上用实测低阶载荷交错拟合并扣除可解释的频谱分量。对剩余频谱的局部幅值、斜率和离散程度，分别学习早中、中晚边界的浅层梯度提升分类器与逻辑回归。两把源刀互验选其与原判别器的权重。对照只用三向力，补充试验也让模型看到目标刀同期无标签振动和声发射。','',
        *table(['输入','C1 准确率','C4 准确率','C6 准确率','等权准确率','Macro-F1'],channel_test),'']
    verify=[load(HERE/f'verification/C{t}.json') for t in TOOLS]
    for t,r in zip(TOOLS,verify):
        assert r['code']==sha(HERE/'verify_transition.py') and r['paired']==sha(HERE/f'paired/C{t}/pred.npz') and r['transition']==sha(HERE/f'transition/C{t}/pred.npz')
        assert all(r[k]==sha(HERE/f'{k}/C{t}/pred.npz') for k in ('increments','blade_rates'))
        assert set(r['checks'])=={'real',*map(str,SEEDS)} and all(z['records']==315 and z['identical'] for z in r['checks'].values())
    additional=['## 实测周期、分界及磨损增量的独立复验','',
        f'在相同 SVM 和晚期增强流程下，将共享核心换为实测周期一致性 Tucker，准确率由 {m.loc["previous","acc"]:.3f}% 变为 {m.loc["paired","acc"]:.3f}%。在同一批生成样本上加入实测切次对的分界判别后，达到 {m.loc["transition","acc"]:.3f}%。对应的实测数据训练准确率为 {real.loc["transition","acc"]:.3f}%，整套晚期增强的配对差为 {m.loc["transition","acc"]-real.loc["transition","acc"]:+.3f} 个百分点。', '',
        f'把源刀上实测切次间的连续磨损增量作为额外监督，三刀准确率达 {m.loc["increments","acc"]:.3f}%。该版本的晚期增强相对匹配无增强改变 {int(next(row["changed"] for row in all_rows if row["method"]=="increments"))} 个输出标签。', '',
        '重新训练时，在内存中把目标刀的磨损、阶段和切次号遮蔽，另用随机种子 846197 打乱目标记录。独立计算各模型的共有输入，重训晚期生成器。从三个种子的每一个增强样本的锚点、核心、频谱和修正量，到周期一致性 Tucker、切次间分界判别、整刀增量、分刃增量四种模型各自的有增强及无增强预测，逐项一致。', '',
        '本目录中，`paired_tensor.py` 构造奇、偶转实测张量，`run_paired_tensor.py` 训练新的共享投影和生成样本，`run_transition.py` 增加切次间分界判别，`run_increments.py` 利用源刀实测磨损增量，`run_blades.py` 利用源刀各刃磨损量，`verify_transition.py` 独立重训。训练和复核脚本分别以 1、4、6 作为留出刀参数。','']
    insert=lines.index('## 同输入和复算条件');lines[insert:insert]=additional
    cc=prior_cm[(prior_cm.method==best)&(prior_cm.variant=='full')&(prior_cm.seed!='real')&(prior_cm.tool==4)].sort_values('seed')
    rates=(c.loc[best,1]+100+c.loc[best,6])/3
    best_c4=detail[(detail.method==best)&(detail.variant=='full')&(detail.training=='generated')&(detail.tool==4)].iloc[0]
    description=f'在当前准确率最高的配置中，C4 的早、中、晚召回率分别为 {best_c4.early:.3f}%、{best_c4.middle:.3f}%、{best_c4.late:.3f}%。每个种子平均有 {cc["0_to_1"].mean():.2f} 个早期切次被判为中期、{cc["1_to_2"].mean():.2f} 个中期切次被判为晚期。'
    insert=lines.index('## 分界误差及共同误判')+2;lines[insert:insert]=[description,'',f'如果只把 C4 的准确率提高到 100%，而 C1、C6 保持当前数值，三刀平均会达到 {rates:.3f}%。该数值仅为等权平均的算术检查。','']
    from blade_support import examine
    coverage=examine();c4=coverage[coverage.held==4];names={'source_whole':'源刀整刀平均','source_flutes':'源刀各实测刃','source_subsets':'各实测刃及其全部等权组合'}
    insert=lines.index('## 具体改动及证据')
    lines[insert:insert]=['## C4 的阶段时长能否从源刀插值得到','',
        '对 C1、C6 的三条实测刃宽曲线及其等权组合按原规则求分界。再假设能将 C4 的切次完全按真实加工顺序排序，两处分界允许在源刀覆盖区间内任取整数，并用 C4 真值事后挑最优组合。','',
        *table(['源刀参照','第一分界范围','第二分界范围','C4 最优正确数','C4 最优准确率'],[[names[z.sources],f'{z.lower_min}–{z.lower_max}',f'{z.upper_min}–{z.upper_max}',f'{z.oracle_correct}/315',f'{z.oracle_accuracy:.3f}%'] for z in c4.itertuples()]),'',
        'C4 实测分界是第 117、221 切次。两处均超出源刀所有实测刃分界的范围。表中的上限只约束直接在源刀分界位置之间插值的做法。当前模型可以利用无标签目标信号外推分界；在各刃实测光学曲线与传感器相对响应时点之间另拟合允许外推的回归模型，三刀成绩见配对表。','']
    nine=valid_by_seed.groupby('tool').correct.mean();need_by_cutter=int(np.ceil(checks['minimum_correct']/len(SEEDS)-nine[1]-nine[6]));net=need_by_cutter-nine[4]
    from optical_threshold_audit import audit as audit_thresholds
    optics=audit_thresholds().groupby(['method','observation']).accuracy.mean();insert=lines.index('## 具体改动及证据')
    lines[insert:insert]=['## 如果实际磨损量完全已知','',
        '这项离线对照读取目标刀的真实光学磨损量，单独检查两个通用阈值能解释多少标签。前一列在全部真值上寻找两个阈值的最高准确率，后一列每折只用两把源刀选阈值。两列均使用了正式推断时无法获得的目标光学量。','',
        *table(['提供给判别器的光学量','事后最优统一阈值','仅源刀选阈值'],[[name,f'{optics["oracle_common",key]:.3f}%',f'{optics["source_only",key]:.3f}%'] for key,name in [('measured_um','测得的磨损量（µm）'),('observed_wear_range','在各刀实际测得磨损范围内的相对位置')]]),'',
        f'对应的正式力信号相对磨损校准试验为 {m.loc["relative_wear","acc"]:.3f}%，见配对表。','']
    insert=lines.index('## 分界误差及共同误判')+2
    lines[insert:insert]=[f'三折在每个种子上平均判对 {nine[1]:.2f}、{nine[4]:.2f}、{nine[6]:.2f} 个切次。若 C1、C6 保持这些成绩且三个种子输出一致，C4 至少要判对 {need_by_cutter}/315 个，较本轮需净增 {net:.0f} 个。','']
    (HERE/'PHM2010本轮实验与95%核验.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump(HERE/'共同误判核验.json',dict(methods=list(METHODS),n=2835,possible=int(common.possible.sum()),common_wrong=count,oracle_selection_only_accuracy=oracle,oracle_one_method_per_tool=best_single_cutter,always_wrong_distinct_by_tool=dict(zip(map(str,TOOLS),uni.tolist())),source='逐切次预测.csv.gz',source_sha256=sha(HERE/'逐切次预测.csv.gz')))
    print('BEST',best,correct,valid['accuracy'],'GAP',gap,'oracle_existing',oracle,'common',count,uni.tolist());print(examples.round(2).to_string(index=False))


if __name__=='__main__':audit()
