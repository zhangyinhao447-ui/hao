"""Score sealed subject-level experiments and independently recompute every 3×3 result."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from observations import HERE, PREPARED, digest


SEEDS=('42','2026','3407');TOOLS=(1,4,6)
ARCHIVE=HERE.parent/'PHM2010_分刃曲线迁移'


def read_json(p):return json.loads(p.read_text(encoding='utf8'))


def verify_data(family):
    folder=HERE if family=='integrated' else HERE/family
    groups={}
    for held in TOOLS:
        path=folder/f'C{held}';receipt=read_json(path/'receipt.json');lock=read_json(path/'lock.json')
        assert set(lock['source_tools'])==set(TOOLS)-{held}
        assert all(digest(path/k)==v for k,v in receipt['outputs'].items())
        assert all(digest(HERE.parent/k)==v for k,v in receipt['signature'].items())
        trace=read_json(path/'curves.json');assert set(trace['generated'])==set(SEEDS)
        for seed,value in trace['generated'].items():
            actual=ARCHIVE/f'paired/C{held}/features_{seed}.npz';assert digest(actual)==value
            with np.load(actual) as f:assert len(f['core'])==len(f['anchor'])=={1:109,4:143,6:129}[held]
        if 'retrained_generated' in trace:
            assert set(trace['retrained_generated'])==set(SEEDS) and trace['matching_source_endpoint_plan']
            for seed,value in trace['retrained_generated'].items():
                actual=path/f'features_{seed}.npz'
                assert digest(actual)==value==receipt['outputs'][actual.name]
                with np.load(actual) as f:
                    assert len(f['core'])==len(f['anchor'])==len(f['step'])=={1:109,4:143,6:129}[held]
        with np.load(path/'predictions.npz') as pred, np.load(ARCHIVE/f'increments/C{held}/pred.npz') as old:
            np.testing.assert_array_equal(pred['test'],old['test'])
            for seed in ('real',*SEEDS):np.testing.assert_array_equal(pred['baseline_'+seed],old['full_'+seed])
            groups[held]=(pred['test'].copy(),{k:pred[k].copy() for k in pred.files if k not in ('test','h')})
        tr=np.array(lock['source_rows']);te=groups[held][0];assert len(tr)==630 and len(te)==315 and not set(te).intersection(tr) and len(np.unique(np.r_[te,tr]))==945
    return groups


def evaluate(families):
    bundles={name:verify_data(name) for name in families}
    labels=pd.read_csv(PREPARED/'cuts.csv',usecols=['tool','run','stage_code','signal_row']).set_index('signal_row');frames=[]
    for family,bundle in bundles.items():
        for held,(row_ids,arrays) in bundle.items():
            subset=labels.loc[row_ids];assert (subset.tool==held).all()
            for k,pred in arrays.items():
                variant,seed=k.rsplit('_',1)
                assert set(np.unique(pred))<=set((0,1,2)) and len(pred)==315
                frames.append(pd.DataFrame(dict(experiment=family,model=variant,seed=seed,tool=held,cut=subset.run.to_numpy(),signal_row=row_ids,truth=subset.stage_code.to_numpy(),prediction=pred)))
    records=pd.concat(frames,ignore_index=True);predictions=HERE/'逐切次评估.csv.gz';records.to_csv(predictions,index=False,compression='gzip')
    frame=pd.read_csv(predictions,dtype={'seed':str});frame['hit']=frame.truth==frame.prediction;by_seed=[];scores=[];errors=[]
    for (family,variant,held,seed),g in frame.groupby(['experiment','model','tool','seed']):
        assert len(g)==315 and g.cut.nunique()==315
        cm=np.bincount(3*g.truth+g.prediction,minlength=9).reshape(3,3);correct=int(cm.trace());assert correct==int(g.hit.sum());diag=cm.diagonal()
        row=dict(experiment=family,model=variant,tool=held,seed=seed,correct=correct,n=len(g),accuracy=100*correct/len(g),macro=float(np.mean(200*diag/(cm.sum(0)+cm.sum(1)))))
        by_seed.append(row);errors.append({**row,**{f'{i}_to_{j}':int(cm[i,j]) for i in range(3) for j in range(3)}})
    by_seed=pd.DataFrame(by_seed)
    for (f,m),g in by_seed[by_seed.seed!='real'].groupby(['experiment','model']):
        assert len(g)==9 and g.n.sum()==2835 and set(g.seed)==set(SEEDS)
        accu=g.groupby('tool').accuracy.mean();a=accu.mean();correct=int(g.correct.sum());np.testing.assert_allclose(a,100*correct/g.n.sum(),atol=1e-10,rtol=0)
        measured=frame[(frame.experiment==f)&(frame.model==m)&(frame.seed=='real')].set_index(['tool','cut']).prediction
        synthetic=frame[(frame.experiment==f)&(frame.model==m)&(frame.seed!='real')];matched=measured.reindex(pd.MultiIndex.from_frame(synthetic[['tool','cut']])).to_numpy()
        baseline=frame[(frame.experiment==f)&(frame.model=='baseline')&(frame.seed!='real')].set_index(['tool','cut','seed']).prediction.reindex(pd.MultiIndex.from_frame(synthetic[['tool','cut','seed']])).to_numpy()
        scores.append(dict(experiment=f,model=m,C1=accu.loc[1],C4=accu.loc[4],C6=accu.loc[6],accuracy=a,macro=g.macro.mean(),correct=correct,total=int(g.n.sum()),missing_for_95=max(0,2694-correct),passes_95=bool(a>=95),augmentation_changed=int(np.sum(synthetic.prediction!=matched)),corrected_vs_baseline=int(np.sum(synthetic.hit&(baseline!=synthetic.truth))),spoiled_vs_baseline=int(np.sum((~synthetic.hit)&(baseline==synthetic.truth)))))
    result=pd.DataFrame(scores);result.to_csv(HERE/'各版本结果.csv',index=False,encoding='utf-8-sig',float_format='%.10g');pd.DataFrame(errors).to_csv(HERE/'逐刀逐种子混淆.csv',index=False,encoding='utf-8-sig');result.sort_values('accuracy',ascending=False,inplace=True,kind='stable')
    (HERE/'逐切次复算.json').write_text(json.dumps(dict(sha256=digest(predictions),minimum_correct=2694,n=2835,summary=result.to_dict('records')),indent=2,ensure_ascii=False),encoding='utf8')
    print(result[['experiment','model','C1','C4','C6','accuracy','macro','correct','augmentation_changed']].round(3).to_string(index=False));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('families',nargs='*',default=['integrated']);evaluate(p.parse_args().families)
