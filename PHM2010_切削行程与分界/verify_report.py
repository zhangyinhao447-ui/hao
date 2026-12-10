"""Independent per-cut audit of the compared models, their labels and their blind replays."""
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from observations import HERE,PREPARED,digest


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify():
    data = HERE/'逐切次评估.csv.gz'
    score = read(HERE/'逐切次复算.json')
    assert digest(data)==score['sha256']
    src = read(PREPARED/'inputs.json')
    assert all(digest(PREPARED/k)==src['outputs'][k] for k in ('cuts.csv','turnpoints.json','waves.npy'))
    ground = pd.read_csv(PREPARED/'cuts.csv',usecols=['tool','run','stage_code','signal_row']).rename(columns={'run':'cut','stage_code':'truth'})
    assert len(ground)==len(ground.drop_duplicates(['tool','cut']))==945
    d = pd.read_csv(data,dtype={'seed':str})
    check = d[['tool','cut','truth','signal_row']].drop_duplicates()
    assert len(check.merge(ground,validate='one_to_one'))==945==len(check)
    summary = pd.read_csv(HERE/'各版本结果.csv')
    families = sorted(d.experiment.unique())
    reports = {}
    for tool in (1,4,6):
        generation = read(HERE/'generation_replay'/f'C{tool}.json')
        assert generation['driver']==digest(HERE/'verify_generation.py') and generation['read_target_labels'] is False
        for family in families:
            folder = (HERE if family=='integrated' else HERE/family)/f'C{tool}'
            blind = read(folder/'blind_check.json')
            assert blind['code']==digest(HERE/'verify_inputs.py') and blind['model']==digest(folder/'receipt.json')
            assert blind['source_selection_identical'] and blind['all_matched_predictions_identical']
            trace=read(folder/'curves.json')
            assert trace['generated']==generation['generated']
            if 'retrained_generated' in trace:
                assert trace['matching_source_endpoint_plan'] and set(trace['retrained_generated'])=={'42','2026','3407'}
                assert all(digest(folder/f'features_{s}.npz')==h for s,h in trace['retrained_generated'].items())
            reports[f'{family}/C{tool}']=digest(folder/'blind_check.json')
    candidates = [('上一轮完整方案','integrated','baseline'),('行程内力差异','integrated','contrast_force_full'),
                  ('中央窗频谱的阶段占比校准','cohorts','force_phase_nonzero'),
                  ('中央窗实测历程校准','histories','central_phase_full'),
                  ('进退刀实测历程校准','histories','entry_force_full'),
                  ('进退刀两处分界分别校准','resolution','entry_risk_average')]
    best = summary.sort_values(['accuracy','macro'],ascending=False).iloc[0]
    if 'offsets' in families:
        candidates.append(('低载参照校正后重训两阶段 GAN','offsets','offset_full'))
    if 'events' in families:
        candidates.append(('中央窗按每齿受载相位统计转间波动','events','event_force_resolution'))
    if 'duration' in families:
        candidates.extend([('中央窗固定早中分界后学习中期时长','duration','central_combined_select'),
                           ('进退刀分界与源刀中期时长联合校准','duration','extended_geometry_select')])
    if 'ordering' in families:
        candidates.append(('固定阶段数量后校准相近切次的顺序','ordering','ordered_geometry_select'))
    if 'confirmation' in families:
        candidates.append(('最终主配置（相同信号同分）','confirmation','confirmed_primary'))
    named={(f,k) for _,f,k in candidates}
    named_rows=summary[[tuple(v) in named for v in summary[['experiment','model']].to_numpy()]]
    if not ((named_rows.correct==best.correct)&np.isclose(named_rows.macro,best.macro,rtol=0.,atol=1.e-7)).any():
        candidates.append(('本轮最高实测结果',best.experiment,best.model))
    totals,selected,changed = [],[],[]
    for label,family,name in candidates:
        a = d.query('experiment==@family and model==@name').copy()
        b = d.query("experiment==@family and model=='baseline'")[['tool','cut','seed','prediction']].rename(columns={'prediction':'old'})
        a = a.merge(b,on=['tool','cut','seed'],validate='one_to_one')
        a['correct'] = a.truth==a.prediction
        real = a.loc[a.seed=='real',['tool','cut','prediction']].rename(columns={'prediction':'matched_real'})
        a = a[a.seed!='real'].merge(real,on=['tool','cut'],validate='many_to_one')
        a.insert(0,'方案',label)
        assert len(a)==2835
        row = summary[(summary.experiment==family)&(summary.model==name)].iloc[0]
        metrics=[]
        for (t,s),g in a.groupby(['tool','seed']):
            assert len(g)==g.cut.nunique()==315
            counts = pd.crosstab(g.truth,g.prediction).reindex(index=range(3),columns=range(3),fill_value=0).to_numpy()
            hit = np.trace(counts)
            acc = 100*hit/315
            f1 = 100*f1_score(g.truth,g.prediction,labels=[0,1,2],average='macro',zero_division=0)
            metrics.append(dict(方案=label,experiment=family,model=name,tool=t,seed=s,correct=hit,total=315,accuracy=acc,macro=f1,
                 early_to_middle=counts[0,1],middle_to_late=counts[1,2],
                 corrected=int(np.sum((g.old!=g.truth)&g.correct)),new_error=int(np.sum((g.old==g.truth)&~g.correct)),
                 augmentation_changed=int(np.sum(g.prediction!=g.matched_real))))
        m = pd.DataFrame(metrics)
        assert m.correct.sum()==row.correct and len(m)==9
        np.testing.assert_allclose([m.accuracy.mean(),m.macro.mean()],[row.accuracy,row.macro],rtol=1.e-8)
        selected.extend(metrics)
        changed.append(a[a.old!=a.prediction])
        totals.append(dict(方案=label,experiment=family,model=name,accuracy=m.accuracy.mean(),macro=m.macro.mean(),
                  correct=int(m.correct.sum()),corrected=int(m.corrected.sum()),new_error=int(m.new_error.sum()),
                  augmentation_changed=int(m.augmentation_changed.sum()),minimum_95=ceil(.95*2835),
                  missing=max(0,ceil(.95*2835)-int(m.correct.sum()))))
    frames = {'主要配置逐刀逐种子复算.csv':pd.DataFrame(selected),'相对上一轮逐切次改判.csv':pd.concat(changed,ignore_index=True),
              '主要配置汇总.csv':pd.DataFrame(totals)}
    for filename,frame in frames.items():
        frame.to_csv(HERE/filename,index=False,encoding='utf-8-sig')
    status = dict(verification_code=digest(Path(__file__)),labels_sha256=src['outputs']['cuts.csv'],
                 original_waveforms_sha256=src['outputs']['waves.npy'],predictions_sha256=digest(data),fold_replays=reports,
                 independently_regenerated=[1,4,6],independent_cutters=3,measured_cuts=945,seed_cut_pairs=2835,
                 minimum_correct=ceil(.95*2835),highest_correct=int(best.correct),highest_accuracy=float(best.accuracy),
                 passes_95=bool(best.accuracy>=95),output={k:digest(HERE/k) for k in frames})
    (HERE/'独立核验.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf8')
    print(pd.DataFrame(totals).round(3).to_string(index=False))


if __name__=='__main__':
    verify()
