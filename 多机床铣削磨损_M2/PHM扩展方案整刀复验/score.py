"""Unseal predictions, rebuild both test label sets and aggregate by independently held-out cutter."""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from primary import ROOT, PHM, digest, write_json, incumbent
from verify_primary import DATA, PREPARED, optical

sys.path.insert(0, str(ROOT.parent))
import prepare_m2

SEEDS = incumbent.SEEDS
ARMS = ['A_仅三均值','B_加源刀Tucker','C_再加晚期增强','D_PHM扩展完整方案']
STEPS = ['扩展同流程仅实测','扩展校准前','相位分界','加进退刀分界','加阶段时长']
OLD = '原M2完整方案'
M = ['准确率','Macro-F1','早期召回','中期召回','晚期召回']


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_csv(frame,name):
    frame.to_csv(ROOT/name,index=False,encoding='utf-8-sig',float_format='%.9f')


def run():
    packed = ROOT.parent/'one_slice_per_run'
    m2_truth, _ = prepare_m2.annotate()
    index = pd.read_csv(packed/'per_tool_wear_stage_labels.csv').sort_values('signal_row')
    np.testing.assert_array_equal(m2_truth.file,index.file)
    np.testing.assert_array_equal(m2_truth.stage_code,index.stage_code)
    assert index.sha256.is_unique
    phm_index = pd.read_csv(PREPARED/'cuts.csv').sort_values('signal_row')
    info=read_json(PREPARED/'inputs.json')
    frames=[]
    scores=[]
    checks={}
    with zipfile.ZipFile(DATA/info['archive']) as archive:
        for dataset,cutter,table in [('PHM',k,phm_index) for k in (1,4,6)]+[('M2',k,index) for k in (4,5,6)]:
            on_m2=dataset=='M2'
            tool=('T' if on_m2 else 'C')+str(cutter)
            true=table[table.tool==cutter]
            y=m2_truth[m2_truth.tool==cutter].stage_code.to_numpy() if on_m2 else optical(archive,cutter)[0]
            np.testing.assert_array_equal(y,true.stage_code)
            assert set(true.sha256).isdisjoint(table.loc[table.tool!=cutter,'sha256'])
            root = ROOT/'expanded'/f'm2_{cutter}' if on_m2 else ROOT/'reference'/f'phm_{cutter}'
            certify=read_json(root/'verification.json')
            assert certify['predictions']==digest(root/'predictions.npz')
            assert set(certify['labeled_source_tools'])==set(table.loc[table.tool!=cutter,'tool'])
            early_root=ROOT/'strict_source'/tool
            if on_m2:
                early=read_json(early_root/'verified.json')
                assert early['prediction_sha256']==digest(early_root/'predictions.npz')
                with np.load(early_root/'plan.npz') as plan:
                    assert np.isin(plan['left'],table.loc[(table.tool!=cutter)&(table.stage_code==2),'signal_row']).all()
                    assert np.isin(plan['right'],table.loc[(table.tool!=cutter)&(table.stage_code==2),'signal_row']).all()
            checks[tool]=dict(target_files=len(y),true_counts=np.bincount(y,minlength=3),D_vs_real_different={})
            with np.load(root/'predictions.npz') as final:
                np.testing.assert_array_equal(final['test'],true.signal_row.to_numpy())
                for seed in SEEDS:
                    if on_m2:
                        with np.load(early_root/'predictions.npz') as src:
                            np.testing.assert_array_equal(src['test'],final['test'])
                            abc=[src['mean'],src['tucker'],src[f'generated_{seed}']]
                    else:
                        first=PHM.parent/'PHM2010_当前方案四组复验'/'results'/tool
                        with np.load(first/f'seed_{seed}.npz') as src:
                            np.testing.assert_array_equal(src['te'],final['test'])
                            abc=[src[k+'_common'] for k in ('mean','tucker','generated')]
                    pred=dict(zip(ARMS,[*abc,final[f'confirmed_primary_{seed}']]))
                    pred.update(dict(zip(STEPS,[final['confirmed_primary_real'],*[final[f'{k}_{seed}'] for k in
                        ('baseline','event_force_resolution','entry_plus_force_resolution','extended_geometry_select')]])))
                    if on_m2:
                        with np.load(ROOT/'source'/f'fold_T{cutter}_s{seed}.npz') as past:
                            np.testing.assert_array_equal(past['te'],final['test'])
                            for k,z in zip(('mean','tucker'),abc[:2]):
                                np.testing.assert_array_equal(past[k+'_common'],z)
                            pred[OLD]=past['full_common']
                            pred['原M2晚期增强']=past['generated_common']
                    checks[tool]['D_vs_real_different'][str(seed)]=int((pred[ARMS[-1]]!=pred[STEPS[0]]).sum())
                    frames.append(pd.DataFrame(dict(数据集=dataset,刀具=tool,种子=seed,切次=true.run.to_numpy(),
                        文件=true.file.to_numpy(),行号=final['test'],真实阶段=y,**pred)))
                    for method,labels in pred.items():
                        assert np.isin(labels,(0,1,2)).all()
                        cm=confusion_matrix(y,labels,labels=[0,1,2])
                        n=int(cm.trace())
                        measures=[100*n/len(y),100*f1_score(y,labels,labels=[0,1,2],average='macro'),*(100*cm.diagonal()/cm.sum(1))]
                        scores.append(dict(数据集=dataset,刀具=tool,种子=seed,组别=method,判对=n,总数=len(y),
                            **dict(zip(M,measures)),**{f'实{i}判{j}':int(cm[i,j]) for i in range(3) for j in range(3)}))
    cases=pd.concat(frames,ignore_index=True)
    assert not cases.duplicated(['数据集','刀具','切次','种子']).any()
    assert len(cases)==3*(2784+945)
    grid=pd.DataFrame(scores)
    by_tool=grid.groupby(['数据集','刀具','组别'],as_index=False,sort=False)[M].mean()
    summary=by_tool.groupby(['数据集','组别'],as_index=False,sort=False)[M].mean()
    for row in summary.to_dict('records'):
        data=cases[cases['数据集']==row['数据集']]
        np.testing.assert_allclose(100*np.mean(data[row['组别']]==data['真实阶段']),row['准确率'])
    ref=pd.read_csv(PHM.parent/'PHM2010_当前方案四组复验'/'四组消融与配对对照.csv')
    np.testing.assert_allclose(summary[(summary['数据集']=='PHM')&summary['组别'].isin(ARMS)][M],
                               ref.iloc[:4][M],rtol=0,atol=1e-8)
    write_csv(summary[summary['组别'].isin(ARMS)],'双数据集四组消融.csv')
    write_csv(summary,'四组与配对诊断.csv')
    write_csv(by_tool,'逐刀结果.csv')
    write_csv(grid,'逐刀逐种子与混淆计数.csv')
    write_csv(cases,'逐文件预测.csv')
    write_json(ROOT/'核验.json',checks)
    for cutter in (1,4,6):
        checked=read_json(ROOT/'reference'/f'phm_{cutter}'/'selection'/'verified.json')
        assert checked['source_validation_tables_equal'] and checked['calibration_implementation']==digest(ROOT/'m2_inputs.py')
    manuscript=['PHM 扩展方案移植至 M2 的四组整刀留出实验','',
        '每个数据集各有三把独立刀。每折以两把源刀的所有标注切次训练，整把目标刀留出。'
        'PHM 每折为 630 个训练切次、315 个测试切次，M2 为 1,856 个训练文件、928 个测试文件。'
        '对每把留出刀先按 42、2026、3407 三个生成种子等权平均，再对三把刀等权平均。'
        'Macro-F1 按折和种子分别计算。','',
        'A 使用三向平均力。B 加入源刀 Tucker 波动特征。C 使用与源刀磨损进度对应的插值和两阶段生成，只增强晚期。'
        'D 加入 PHM 完整的共享张量迁移、相位与进退刀分界、阶段时长校准和整刀排序。每折的两个有标签源刀互验确定拟合参数。'
        'D 在推理时使用整把目标刀的无标签实测信号。目标刀的切次序号、磨损量和阶段标签均未输入识别模型。','',
        '生成器在两套数据上都以源刀切次表示进度，加工条件的两列保持停用。C 和 D 每折共享晚期端点、插值位置、合成数量和三个种子。'
        'M2 留出 T4、T5、T6 时每个种子分别增补 186、205、195 个晚期样本。'
        '保留 M2 原有的磨损阶段评价标签，评分时从原始文件清单和实测磨损曲线重新建立真值。','',
        'M2 稳定段直接使用 25 kHz 的 4,096 点实测三向力。进退刀编码的采样率从原生 25 kHz 转为 PHM 所需的 50 kHz。'
        '可用物理带宽上限仍为 12.5 kHz。PHM 中的 10,400 转/分频率搜索中心、三齿相位划分、阶段分界网格和全部候选规则保持原设置。'
        'M2 实际使用四刃刀，因此三等分是编码假设。数据来源 https://www.sciencedirect.com/science/article/pii/S2352340923006741','',
        '三刀平均结果（%）',summary[summary['组别'].isin([*ARMS,STEPS[0],OLD])].to_string(index=False,float_format='%.3f'),'',
        '完整方案逐刀结果（%）',by_tool[by_tool['组别']==ARMS[3]].to_string(index=False,float_format='%.3f'),'',
        '重复核验使用同一套最终判决代码，在 PHM C1、C4、C6 上逐切次核对分界、时长和最终预测，'
        '并在原 PHM 源刀上复现上游选参。两套数据均以两个不同的目标输入排列核验。'
        '原 M2 完整方案使用实际接触时间及加工条件，其结果列作历史对照。','',
        '先运行 measure.py reference，然后对 4、5、6 分别运行 measure.py、source_arms.py、strict_source.py 和 primary.py m2。'
        '对 1、4、6 分别运行 primary.py phm 和 verify_selection.py，最后运行 score.py。'
    ]
    (ROOT/'复验报告.txt').write_text('\n'.join(manuscript)+'\n',encoding='utf-8-sig')
    write_json(ROOT/'运行记录.json',dict(seeds=list(SEEDS),script_hashes={s.name:digest(s) for s in ROOT.glob('*.py')},
        primary_phm_modules={p.name:digest(p) for p in PHM.glob('*.py')},source_exposure_unit='cut',
        phase_nominal_rpm=10400,phase_sectors=3,m2_native_sample_rate=25000,edge_sample_rate=50000,
        m2_label_checksum=digest(packed/'per_tool_wear_stage_labels.csv'),phm_label_checksum=digest(PREPARED/'cuts.csv'),
        outputs={k:digest(ROOT/k) for k in ('双数据集四组消融.csv','逐刀逐种子与混淆计数.csv','逐文件预测.csv','复验报告.txt')}))
    print(summary[summary['组别'].isin([*ARMS,STEPS[0],OLD])].to_string(index=False,float_format='%.4f'))
    print(by_tool[(by_tool['数据集']=='M2') & by_tool['组别'].isin([ARMS[2],ARMS[3],STEPS[0],OLD])].to_string(index=False,float_format='%.4f'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
