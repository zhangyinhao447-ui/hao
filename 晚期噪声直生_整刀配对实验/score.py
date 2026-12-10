# -*- coding: utf-8 -*-
"""Score only after all 18 held-cutter predictions have been sealed and hashed."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from generator import PairNet, conditional, f32
from protocol import AUDIT, HERE, M2, PHM_DATA, SEEDS, SETS, digest, dump, network, read


READOUT = {'direct':'校准前','confirmed_primary':'校准后'}
MEASURES = ['准确率','Macro-F1','晚期召回率']
ARMS = {'A':'原方案','B':'噪声直生','strict':'噪声直生（推理无插值）'}


def save(frame,name):
    frame.to_csv(HERE/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.9f')


def results(y,p):
    cm = confusion_matrix(y,p,labels=[0,1,2])
    tp = cm.diagonal()
    n = cm.sum(axis=1)
    f1 = 2*tp / (n+cm.sum(axis=0))
    rec = 100*tp/n
    numbers = [100*tp.sum()/n.sum(),100*f1.mean(),rec[2]]
    np.testing.assert_allclose(numbers,[(p==y).mean()*100,f1_score(y,p,labels=[0,1,2],average='macro')*100,
                                       recall_score(y,p,labels=[2],average='macro')*100],atol=1e-12)
    return dict(zip(MEASURES,numbers),早期召回率=rec[0],中期召回率=rec[1],
                晚期精确率=100*tp[2]/max(cm[:,2].sum(),1),晚期F1=100*f1[2]),cm


def paired(frame, keys):
    common = frame[frame['方案'].isin([ARMS['A'],ARMS['B']])]
    a = common[common['方案']==ARMS['A']].set_index(keys)[MEASURES]
    b = common[common['方案']==ARMS['B']].set_index(keys)[MEASURES].loc[a.index]
    return (b-a).reset_index()


def mktable(frame, precision=3):
    fmt=lambda x: f'{x:.{precision}f}' if isinstance(x,(float,np.floating)) else str(x)
    lines=['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    lines+=['| '+' | '.join(map(fmt,row))+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def verify_noise_only(file, weights_file):
    # Inputs to this check are only model parameters, stored normalization, and
    # random values. No source or target feature, interpolation or wear is read.
    state=torch.load(weights_file,map_location='cpu',weights_only=True)
    errors=[]
    with np.load(file) as z, torch.no_grad():
        for donor,values in state.items():
            ix=z['donor']==int(donor)
            dim=len(values['mean'])-3
            first, head=PairNet(dim),network(11,dim+59)
            first.load_state_dict(values['first'])
            head.load_state_dict(values['second'])
            pair=first(f32(z['z'][ix]),f32(z['z0'][ix]))
            out=conditional(head,pair[:,:3],f32(z['zc'][ix]))
            base=pair*values['sd']+values['mean']
            core=out[:,:dim]*values['sd'][3:]+values['mean'][3:]
            for replay,saved in ((base,z['B_base'][ix]),(core,z['B_core_raw'][ix])):
                errors.append(float(abs(replay.numpy()-saved).max()))
                np.testing.assert_allclose(replay.numpy(),saved,rtol=2e-6,atol=2e-6)
    return max(errors)


def main():
    torch.set_num_threads(1)
    receipts = {}
    noise_errors=[]
    for ds,tools in SETS.items():
        for held in tools:
            for s in SEEDS:
                key=ds,held,s
                file=HERE/'正式结果'/ds/str(held)/f'seed_{s}.npz'
                m=read(file.with_suffix('.json'))
                assert m['result']==digest(file) and m['weights']==digest(file.parent/f'weights_{s}.pt')
                assert m['reference_file_decisions_verified'] and m['synthetic_by_stage'][:2]==[0,0]
                assert all(digest(HERE/k)==v for k,v in m['scripts'].items())
                noise_errors.append(verify_noise_only(file,file.parent/f'weights_{s}.pt'))
                receipts[key]=(file,m)
    assert len(receipts)==18
    rows=[]; counts=[]; pairs=[]; diag=[]; files=[]; strict=[]; reproductions=[]; stages=[]
    truth_files={'M2':M2/'one_slice_per_run/per_tool_wear_stage_labels.csv','PHM':PHM_DATA/'prepared/cuts.csv'}
    for ds,src in truth_files.items():
        truth=pd.read_csv(src,usecols=['file','signal_row','run','tool','stage_code']).sort_values('signal_row')
        assert not truth.signal_row.duplicated().any()
        for held in SETS[ds]:
            tool=('T' if ds=='M2' else 'C')+str(held)
            local=truth[truth.tool==held]
            for seed in SEEDS:
                file,m=receipts[ds,held,seed]
                ident=dict(数据集=ds,留出刀=tool,种子=seed)
                reproductions.append(dict(**ident,**m['original_retraining']))
                for log in m['donor_logs']:
                    item=dict(**ident,源刀=log['donor'],真实晚期数量=log['n_late_real'],生成数=log['n'],核心维数=log['core_dim'],
                              固定局部噪声打乱三均值的核心RMS=log['fixed_noise_force_shuffle_rms'],
                              固定三均值翻转局部噪声的核心RMS=log['fixed_force_noise_flip_rms'])
                    for arm in ('A','B'):
                        d=log[arm+'_final_order']
                        item.update({arm+'_'+k:v for k,v in {**log[arm+'_pairing'],**log[arm+'_steps'],
                                     'order_pairs':d['pairs'],'order_violations':d['violations']}.items()})
                    diag.append(item)
                with np.load(file) as z:
                    np.testing.assert_array_equal(z['ids'],local.signal_row)
                    y=local.stage_code.to_numpy()
                    rec=pd.DataFrame(dict(**ident,文件=local.file.to_numpy(),行号=z['ids'],加工序号=local.run.to_numpy(),真值=y))
                    for stage in ('direct','baseline','event_force_resolution','entry_plus_force_resolution','extended_geometry_select','confirmed_primary'):
                        pa,pb=z['A_'+stage],z['B_'+stage]
                        stages.append(dict(**ident,入口=stage,判决不同=int((pa!=pb).sum())))
                    for where,label in READOUT.items():
                        a,b,test=[z[arm+'_'+where] for arm in ARMS]
                        strict.append(dict(**ident,读出=label,换限幅中心后判决不同=int((b!=test).sum())))
                        sigs={}
                        for arm,pred in zip(ARMS,(a,b,test)):
                            metrics,cm=results(y,pred)
                            rows.append(dict(**ident,方案=ARMS[arm],读出=label,**metrics))
                            rec[arm+'_'+label]=pred
                            sigs[arm]=metrics
                            counts.append(dict(**ident,方案=ARMS[arm],读出=label,
                                               **{f'true_{i}_pred_{j}':cm[i,j] for i in range(3) for j in range(3)}))
                        pairs.append(dict(**ident,读出=label,实测数=len(y),实测晚期=int((y==2).sum()),
                                          改判=int((a!=b).sum()),由错改对=int(((a!=y)&(b==y)).sum()),
                                          由对改错=int(((a==y)&(b!=y)).sum()),
                                          晚期挽回=int(((y==2)&(a!=2)&(b==2)).sum()),
                                          晚期新增漏判=int(((y==2)&(a==2)&(b!=2)).sum()),
                                          新增误报晚期=int(((y!=2)&(a!=2)&(b==2)).sum()),
                                          纠正误报晚期=int(((y!=2)&(a==2)&(b!=2)).sum())))
                    files.append(rec)
    per=pd.DataFrame(rows)
    metrics=MEASURES+['早期召回率','中期召回率','晚期精确率','晚期F1']
    bytool=per.groupby(['数据集','留出刀','读出','方案'],sort=False,as_index=False)[metrics].mean()
    totals=bytool.groupby(['数据集','读出','方案'],sort=False,as_index=False)[metrics].mean()
    ref=pd.read_csv(AUDIT/'总表.csv')
    for row in totals[totals['方案']==ARMS['A']].to_dict('records'):
        old=ref[(ref['方法']=='完整方案')&(ref['数据集']==row['数据集'])&
                (ref['判决方式']==('直接分类' if row['读出']=='校准前' else '整刀校准'))].iloc[0]
        np.testing.assert_allclose([row[k] for k in metrics[:5]],old[metrics[:5]].to_numpy(float),rtol=0,atol=1e-7)
    detail=pd.concat(files,ignore_index=True)
    assert len(detail)==(2784+945)*3 and not detail.duplicated(['数据集','行号','种子']).any()
    g=['数据集','读出']
    delta=paired(totals,g)
    deltac=paired(bytool,['数据集','留出刀','读出'])
    ch=pd.DataFrame(pairs)
    sizes=[]
    for ds,tools in SETS.items():
        for held in tools:
            tool=('T' if ds=='M2' else 'C')+str(held)
            fold=ch[(ch.数据集==ds)&(ch.留出刀==tool)]
            m=receipts[ds,held,SEEDS[0]][1]
            assert all(receipts[ds,held,s][1]['synthetic_by_stage']==m['synthetic_by_stage'] for s in SEEDS)
            sizes.append(dict(数据集=ds,留出刀=tool,源刀实测=m['n_real'],每种子仅晚期生成=m['late_synthetic'],
                              测试实测=int(fold.实测数.iloc[0]),测试实测晚期=int(fold.实测晚期.iloc[0])))
    sizes=pd.DataFrame(sizes)
    cc=ch.groupby(g,sort=False,as_index=False)[['改判','由错改对','由对改错','晚期挽回','晚期新增漏判','新增误报晚期','纠正误报晚期']].sum()
    d=pd.DataFrame(diag); diag_rows=[]
    for ds,tab in d.groupby('数据集',sort=False):
        for arm in ('A','B'):
            avg=lambda k: np.average(tab[k],weights=tab['生成数'])
            key=lambda k: arm+'_'+k
            diag_rows.append(dict(数据集=ds,方案=ARMS[arm],累计生成=int(tab['生成数'].sum()),
                    完全采用=int(tab[key('full')].sum()),部分采用=int(tab[key('partial')].sum()),回退=int(tab[key('rollback')].sum()),
                    顺序违例率=100*tab[key('order_violations')].sum()/tab[key('order_pairs')].sum(),
                    三均值标准差比=avg(key('force_sd_ratio')),核心标准差比=avg(key('core_sd_ratio')),
                    配对预测RMSE=avg(key('intact_rmse')),打乱配对RMSE=avg(key('shuffled_rmse'))))
    diagnostic=pd.DataFrame(diag_rows)
    noisecheck=d.groupby('数据集',sort=False).apply(lambda t:pd.Series({
        '固定局部噪声打乱三均值的核心RMS':np.average(t['固定局部噪声打乱三均值的核心RMS'],weights=t['生成数']),
        '固定三均值翻转局部噪声的核心RMS':np.average(t['固定三均值翻转局部噪声的核心RMS'],weights=t['生成数'])
        }),include_groups=False).reset_index()
    sensitivity=pd.DataFrame(strict).groupby(g,sort=False,as_index=False)['换限幅中心后判决不同'].sum()
    stage_counts=pd.DataFrame(stages).groupby(['数据集','入口'],sort=False,as_index=False)['判决不同'].sum()
    re=pd.DataFrame(reproductions)
    for df,name in ((per,'逐刀逐种子'),(pd.DataFrame(counts),'混淆矩阵'),(bytool,'逐刀指标'),(totals,'总体指标'),
                    (delta,'总体配对差'),(deltac,'逐刀配对差'),(ch,'逐刀改判'),(cc,'改判汇总'),
                    (d,'逐源刀生成诊断'),(diagnostic,'生成诊断汇总'),(noisecheck,'生成器条件敏感性'),(sensitivity,'推理无插值敏感性'),
                    (sizes,'每折样本数'),(stage_counts,'各层判决差异'),(re,'原方案重训核验'),(detail,'逐文件预测')):
        save(df,name)
    total=totals[totals['方案'].isin(['原方案','噪声直生'])][g+['方案']+MEASURES]
    after=delta[delta['读出']=='校准后'].set_index('数据集')
    first_loss=delta[delta['读出']=='校准前'].set_index('数据集')['晚期召回率']
    changed=ch[(ch['读出']=='校准后') & (ch['改判']>0)]
    changed_cols=['数据集','留出刀','种子','改判','由错改对','由对改错','晚期新增漏判']
    overview=(f"校准前，噪声直生版的晚期召回率在 M2、PHM 分别变化 {first_loss['M2']:+.3f} 和 {first_loss['PHM']:+.3f} 个百分点。"
              f"校准后，准确率相对原方案分别变化 {after.loc['M2','准确率']:+.3f} 和 {after.loc['PHM','准确率']:+.3f} 个百分点。")
    report=[
        '# M2 与 PHM 仅晚期增强的噪声直生配对实验',
        overview,
        '两组逐折使用相同的两个有标签源刀、同一无标签目标刀、三轴 4096 点窗、共享 Tucker 坐标、真实训练文件、合成数量、SVM、边界保护以及源刀预选的整刀校准规则。M2 每刀 928 个文件，PHM 每刀 315 个。每个数据集各有三把独立留出刀，三个随机种子取 42、2026、3407。所有 18 组配对的预测封存后再用目标真值评分。',
        '## 分类对比',
        '先计算每把刀每个种子的准确率、三类等权 Macro-F1、实测晚期召回率，再等权平均。各指标单位为 %，差值为百分点。校准前取共享张量与阶段适配之后的逐文件分类头。校准后取整把匿名目标刀的最终离线分界判决。',
        mktable(total),'### 噪声直生减去原方案',mktable(delta),'### 逐刀差值',mktable(deltac),
        '## 具体改了哪些预测','下表按测试文件与种子累计。同一文件可在三个种子中重复计数。晚期挽回为原方案漏判、新方案正确识别的晚期文件数。',mktable(cc),
        '校准后出现判决变化的留出刀与种子如下。',mktable(changed[changed_cols]),
        '## 每折数据',mktable(sizes),'## 训练与生成',
        '原方案以磨损曲线加权的特征插值为起点，用残差调整三向均值和 Tucker 核心。新方案第一阶段只接收 8 维随机向量，直接输出三向均值。第二阶段接收这三个均值及独立的 8 维局部噪声，输出配套的核心。各维在源刀坐标中标准化，合成后还原到同一折分类器的坐标。训练保留原来的条件 WGAN-GP、单调性、配对的实测频谱辅助监督和两个训练轮段。每把源刀每个轮段 180 次生成器更新、360 次判别器更新，每批 32。两组训练预算相同，网络输入及参数量随生成方式改变。',
        '新方案在训练批内按源刀磨损进度排列一维均匀噪声，另外七维为独立高斯噪声。训练用实测晚期样本对作为真实分布，并在相近进度的四个分组内，以 16 个固定投影比较生成特征和插值特征的分布，权重 0.1。第二阶段训练时以实测三均值为条件，在合成时以第一阶段输出为条件。插值特征不进入两个生成器。',
        '为保持原决策流程，主比较沿用插值中心限幅、源刀磨损分数投影和支持向量保护。被保护而回退的样本使用各方案自己的第一轮生成核心。另将限幅中心换成新方案自己的初始核心，检查推理时完全去掉插值特征值的影响。两种限幅所得逐文件差异如下。',mktable(sensitivity),
        '## 生成诊断',
        '标准差比按生成特征与同源刀晚期实测特征逐维计算，源刀标准差下限为 0.05，再按生成数加权。顺序违例率按同源刀可比次序对累计，计量生成特征的源刀磨损估计是否随预设进度递增。配对 RMSE 用仅在实测晚期拟合的岭回归从三均值预测核心，对照保持所有边际值并随机打乱生成核心 32 次。它反映与源刀线性条件关系的相容性。',mktable(diagnostic),
        '固定局部噪声后打乱第一阶段的三均值，再计算第二阶段原始输出的变化。RMS 使用源刀晚期实测数据标准化后的核心坐标，两个干预的幅度不同。',mktable(noisecheck),
        '## 原方案与复现核验',
        '原方案从归档特征重新拟合分类器并运行完整解码，对全部文件、种子、直接分类及五个校准读出逐项核对。同时从源刀数据重新训练原生成器与条件频谱头，独立检查最终分类；逐折最大特征差与判决差记录在原方案重训核验.csv。总体三个主指标与原始统一对比表逐项比对，容差为 0.0000001 个百分点。',
        f'对新版的所有源刀模型，仅用保存的权重、源刀标准化常数和随机数重新生成三均值及保护前核心，与原生成批次的最大绝对误差为 {max(noise_errors):.3g}。',
        '在实验目录运行 `python -m run M2 4 5 6` 和 `python -m run PHM 1 4 6`，随后运行 `python -m score`。'
        '正式结果目录按数据集、留出刀、种子保留了生成特征、噪声、模型权重、匿名预测、规则及代码哈希。'
        '与原方案相同，第一轮判别器采用原有组尺度下的共享坐标和原始工况条件，第二轮使用源刀标准化坐标。评分覆盖全部留出文件和预定种子。'
    ]
    (HERE/'实验报告.md').write_text('\n\n'.join(report)+'\n',encoding='utf8')
    dump(HERE/'评分核验.json',dict(fold_seeds=len(receipts),paired_file_seeds=len(detail),independent_tools=6,
         truth_files={k:digest(v) for k,v in truth_files.items()},source_reference_table=digest(AUDIT/'总表.csv'),
         predictions=digest(HERE/'逐文件预测.csv'),score_script=digest(HERE/'score.py'),
         noise_only_replay_max_abs_error=max(noise_errors),
         max_A_train_feature_error=re[['warm','core','spec']].max().to_dict(),
         A_train_mismatch=re[['direct_mismatch','final_mismatch']].sum().to_dict()))
    print(total.to_string(index=False),delta.to_string(index=False),deltac.to_string(index=False),
          cc.to_string(index=False),diagnostic.to_string(index=False),sensitivity.to_string(index=False),
          stage_counts.to_string(index=False),re.max(numeric_only=True).to_dict(),sep='\n\n')


if __name__=='__main__':
    main()
