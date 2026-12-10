"""Offline scoring. The fitting programs do not import this module."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
import torch
from inputs import ROOT, CACHE, SETS, SEEDS
from prepare import PHM, M2, M2_REFERENCE, sha, write
from train import MODULES

METRICS=['准确率','Macro-F1','早期召回','中期召回','晚期召回']
OUR={'A_仅三均值':'A_仅三均值','B_加源刀Tucker':'B_加源刀Tucker',
     'C_再加晚期增强':'C_再加晚期增强','D_PHM扩展完整方案':'D_含进退刀',
     '扩展同流程仅实测':'D_含进退刀仅实测'}
NAMES={'LS_SOM':'LS–SOM','FAADG':'FAADG','RAHAN':'RAHAN','CDAGAN':'CDAGAN','Cai_MFSAN':'Cai–MFSAN'}


def measure(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2])
    rec=100*cm.diagonal()/cm.sum(1)
    return {**dict(zip(METRICS,[100*np.mean(p==y),100*f1_score(y,p,average='macro',
            labels=[0,1,2],zero_division=0),*rec])),
            **{f'真{a}判{b}':int(cm[a,b]) for a in range(3) for b in range(3)}}


def seal():
    cfg=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
    times={}
    for method in MODULES:
        records=[]
        for name,tools in SETS.items():
            for h in tools:
                source=pd.read_csv(CACHE/f'{name}_source_{h}.csv')
                d=hashlib.sha256(np.sort(source.signal_row.to_numpy()).astype('<i8').tobytes()).hexdigest()
                for s in SEEDS:
                    path=ROOT/'results'/method/name/f'tool_{h}'/str(s)
                    rec=json.loads((path/'fit.json').read_text(encoding='utf8'))
                    assert (rec['method'],rec['dataset'],rec['held'],rec['seed'])==(method,name,h,s)
                    assert rec['src_ids_sha']==d and rec['src_n']==len(source)
                    assert rec['src_class_counts']==np.bincount(source.stage_code,minlength=3).tolist()
                    assert rec['fit']['epochs']==cfg[method]['epochs']
                    assert rec['target_in_fit']==cfg[method]['target_fit']
                    assert all(sha(ROOT/k)==v for k,v in rec['signature'].items())
                    assert sha(path/'prediction.npz')==rec['prediction_sha']
                    expected_hash=json.loads((CACHE/f'{name}_views.json').read_text(encoding='utf8'))['outputs'][cfg[method]['view']]
                    assert rec['view_sha']==expected_hash
                    if method=='CDAGAN':
                        assert rec['fit']['synthetic_for_classifier']==(int((source.stage_code==2).sum())+1)//2
                    records.append([rec['seconds'],rec['device']])
        assert len(records)==18
        times[method]=dict(fits=len(records),training_seconds=sum(v[0] for v in records),
                           devices=sorted(set(v[1] for v in records)))
    assert len(list((ROOT/'results').rglob('fit.json')))==90
    assert len(list((ROOT/'results').rglob('prediction.npz')))==90
    return times


def score():
    times=seal()
    # Open target ground truth only after the full 90 sets of predictions pass verification.
    reference=pd.read_csv(M2_REFERENCE/'逐文件预测.csv')
    cases=[]; examples=[]; evidence={}
    for name,tools in SETS.items():
        table=pd.read_csv(PHM/'cuts.csv' if name=='PHM' else M2/'one_slice_per_run'/'per_tool_wear_stage_labels.csv')
        table=table.set_index('signal_row').sort_index()
        manifest=json.loads((CACHE/f'{name}_manifest.json').read_text(encoding='utf8'))
        assert sha(manifest['force_path'])==manifest['waves_sha']
        waves=np.load(manifest['force_path'],mmap_mode='r')
        digests=np.array([hashlib.sha256(w.tobytes()).hexdigest() for w in waves])
        evidence[name]={}
        for h in tools:
            label=('T' if name=='M2' else 'C')+str(h)
            test=table.index[table.tool==h].to_numpy()
            truth=table.loc[test,'stage_code'].to_numpy()
            other=table.index[table.tool!=h]
            evidence[name][label]=dict(test_n=len(test),train_n=len(other),
                stages=np.bincount(truth,minlength=3),target_repeated_rows=len(test)-len(np.unique(digests[test])),
                source_target_duplicate_hashes=len(np.intersect1d(digests[test],digests[other])))
            with np.load(ROOT/'central_control'/f'{name}_{h}.npz') as central:
                np.testing.assert_array_equal(central['test'],test)
                for s in SEEDS:
                    arch=reference[(reference['数据集']==name)&(reference['刀具']==label)&(reference['种子']==s)].sort_values('行号')
                    np.testing.assert_array_equal(arch['行号'],test)
                    np.testing.assert_array_equal(arch['真实阶段'],truth)
                    np.testing.assert_array_equal(arch['文件'],table.loc[test,'file'])
                    predictions={}
                    for method in MODULES:
                        path=ROOT/'results'/method/name/f'tool_{h}'/str(s)/'prediction.npz'
                        with np.load(path) as pred:
                            np.testing.assert_array_equal(pred['ids'],test)
                            np.testing.assert_array_equal(pred['pred'],pred['proba'].argmax(axis=1))
                            np.testing.assert_allclose(pred['proba'].sum(1),1,atol=1e-5)
                            predictions[NAMES[method]]=pred['pred']
                    predictions.update({new:arch[old].to_numpy() for old,new in OUR.items()})
                    predictions['D_仅中央窗']=central[f'pred_{s}']
                    for method,p in predictions.items():
                        cases.append({'数据集':name,'刀具':label,'种子':s,'方法':method,'测试文件数':len(test),
                                      **measure(truth,p)})
                    examples.append(pd.DataFrame(dict(数据集=name,刀具=label,种子=s,行号=test,
                                  文件=table.loc[test,'file'].to_numpy(),真实阶段=truth,**predictions)))
    scores=pd.DataFrame(cases)
    folds=scores.groupby(['数据集','刀具','方法'],sort=False)[METRICS].mean().reset_index()
    average=folds.groupby(['数据集','方法'],sort=False)[METRICS].mean().reset_index()
    old=pd.read_csv(M2_REFERENCE/'双数据集四组消融.csv')
    for k,v in OUR.items():
        expected=old[old['组别']==k].sort_values('数据集')
        if len(expected)==2:
            now=average[average['方法']==v].sort_values('数据集')
            np.testing.assert_allclose(now[METRICS],expected[METRICS],atol=1e-8)
    earlier=pd.read_csv(PHM.parent.parent/'PHM2010_当前方案四组复验'/'四组消融与配对对照.csv')
    phm=average[(average['数据集']=='PHM')&(average['方法']=='D_仅中央窗')]
    np.testing.assert_allclose(phm[METRICS],earlier[earlier['组别']=='同校准中央窗'][METRICS],atol=1e-8)
    wide=pd.concat(examples,ignore_index=True)
    assert len(wide)==11187 and len(scores[scores['方法'].isin(NAMES.values())])==90
    assert not wide.duplicated(['数据集','刀具','种子','行号']).any()
    for name,df in [('逐刀逐种子及混淆计数',scores),('逐刀均值',folds),('总表',average),('逐文件预测',wide)]:
        df.to_csv(ROOT/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9f')
    files={f.name:sha(f) for f in ROOT.glob('*.csv')}
    write(ROOT/'核验.json',dict(fits=times,folds=evidence,predictions=55935,
          metrics='file-level per held cutter and seed; equal weight seeds followed by cutters',
          versions=dict(python=platform.python_version(),pytorch=torch.__version__,numpy=np.__version__,
                        scipy=scipy.__version__,sklearn=sklearn.__version__),source_scores_sha=sha(M2_REFERENCE/'逐文件预测.csv'),
          outputs=files,central={p.name:sha(p) for p in (ROOT/'central_control').glob('*')}))
    main=[*NAMES.values(),'D_仅中央窗','D_含进退刀']
    report=['近三年五种刀具磨损方法的整刀留出对比','',
            '每种方法完成六个整刀留出折和三个种子，共90组训练。每组分别计算准确率、Macro-F1和三类召回率，再依次对种子和刀具取等权平均。结果均为百分数。','',
            '该对比使用论文机制的本地适配实现。中央窗版本使用同一段传感器数据。本文中央窗与完整方案均另用源刀的连续磨损测量和加工顺序，五种对比方法只获得源刀阶段标签和刀具身份。D 的完整版本额外使用切入、切出及较长的加工记录片段。','']
    for dataset in SETS:
        a=average[average['数据集']==dataset].set_index('方法')
        report.extend([dataset,a.loc[main,METRICS].to_string(float_format=lambda v:f'{v:.3f}'),''])
        for metric in METRICS[:2]:
            best=a.loc[list(NAMES.values()),metric].idxmax()
            report.append(f'{metric}最高的外部方法为 {best}（{a.loc[best,metric]:.3f}%）。中央窗 D 相差 {a.loc["D_仅中央窗",metric]-a.loc[best,metric]:+.3f} 个百分点，完整 D 相差 {a.loc["D_含进退刀",metric]-a.loc[best,metric]:+.3f} 个百分点。')
        v=a.loc['D_含进退刀',METRICS[:2]]-a.loc['D_含进退刀仅实测',METRICS[:2]]
        report.extend([f'完整判决流程中，启用晚期增强相对仅实测的差值为准确率 {v.iloc[0]:+.3f}、Macro-F1 {v.iloc[1]:+.3f} 个百分点。',''])
    report.extend(['逐刀结果（各自三个种子均值）',folds[folds['方法'].isin(main)].to_string(index=False,float_format=lambda v:f'{v:.3f}'),'',
          'M2/T5 早期误判为中期的文件数（分母39）'])
    t5=scores[(scores['数据集']=='M2')&(scores['刀具']=='T5')&(scores['方法'].isin(main))]
    report.append(t5.pivot(index='方法',columns='种子',values='真0判1').loc[main].to_string())
    report.extend(['','同一方法和训练条件跨数据集解读',
          '中央窗 D 使用与五种文献方法相同的原始稳定段；完整 D 在两套数据上统一使用既有的进退刀分界和校准规则。中央窗 D 与完整 D 各沿用原先对应的时长及排序规则，两行之间的差值反映整套配置的差异。',
          '两套数据的六个整刀留出折中，源刀与目标刀之间均无字节完全相同的中央窗。PHM 的 C4 刀内有一对相同的中央窗，两条原始记录均按既定切次计分。',
          '本次每个数据集的三把刀均在前期研究中使用过。三个初始化种子反映训练随机性，独立刀具数仍为三把。分布对齐方法在预测前利用了整把目标刀的无标签信号，本研究评价整刀离线识别。','',
         '总表.csv 同时列出历史 A、B、C 和同流程仅实测对照。逐文件预测.csv 中 0、1、2 分别代表早、中、晚期；逐刀逐种子及混淆计数.csv 的“真0判1”指早期错分为中期。论文来源和逐方法复现差异见《方法与复现口径.txt》。'])
    (ROOT/'实验对比报告.txt').write_text('\n'.join(report),encoding='utf-8-sig')
    print(average[average['方法'].isin(main)].to_string(index=False,float_format=lambda v:f'{v:.3f}'),flush=True)


if __name__=='__main__':
    score()
