"""Estimate which source fits transfer using only donor validation errors and target signals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import local_risk as risk
import resolution_calibration as cal
from incumbent import HERE,SEEDS,Incumbent
from observations import digest
from run_localization import GROUPS
from run_paths import features
from run_travel import export


def run(held,scramble=37103,verify=False):
    model=Incumbent(held)
    src=model.src
    path=HERE/'local_risk'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'local_risk.py',HERE/'resolution_calibration.py',HERE/'history_calibration.py',HERE/'run_paths.py',
           HERE/'run_localization.py',HERE/'incumbent.py',HERE/'engagement.py',HERE/'engagement.json',HERE/'observations.json',
           HERE/'cross_spectra.json',model.previous/'receipt.json',model.generated/'receipt.json']
    sig={str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready=path/'receipt.json'
    if ready.exists():
        checkpoint=json.loads(ready.read_text(encoding='utf8'))
        assert checkpoint['signature']==sig and all(digest(path/k)==v for k,v in checkpoint['outputs'].items())
        if not verify:
            return
    views=features()
    def proposals(donor,f):
        return {v+'|'+k:x for v,z in views.items() for k,x in cal.proposals(z,donor,f.ids,f.ref).items()}
    donors=[g for _,g in src.groupby('tool',sort=True)]
    errors=[];profiles=[]
    for donor in donors:
        val=src[src.tool!=donor.tool.iloc[0]].set_index('signal_row')
        fold=model.fold(donor,val.index.to_numpy())
        p,_,_=model.score(donor,fold)
        estimated=proposals(donor,fold)
        errors.append(risk.examples(p,fold,val.loc[fold.ids],estimated))
        profiles.append({v:risk.fingerprint(x[fold.ids],fold.ref['ht']) for v,x in views.items()})
    lock=dict(source_rows=src.signal_row.to_list(),source_tools=sorted(map(int,src.tool.unique())),signature=sig,
              donor_full_errors=[{k:v[0].tolist() for k,v in err.items()} for err in errors],
              methods=['local','agreement','conditional'])
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    fold=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore],model.test)
    both=proposals(src,fold)
    separate=[proposals(g,fold) for g in donors]
    target={v:risk.fingerprint(x[fold.ids],fold.ref['ht'],full=True) for v,x in views.items()}
    distance={}
    banks={}
    for group,names in GROUPS.items():
        fp=[[item[v][j] for v in names for j in (0,1)] for item in profiles]
        t=[target[v][j] for v in names for j in (0,1)]
        distance[group]=risk.distances(fp,t)
        banks[group]={k:z for k,z in both.items() if k.split('|')[0] in names}
    pred=dict(test=model.test,h=fold.ref['ht'][restore])
    trace={}
    with np.load(model.previous/'pred.npz') as original:
        for seed in ('real',*SEEDS):
            p,_,base=model.score(src,fold,seed)
            np.testing.assert_array_equal(p[restore],original[f'full_{seed}'])
            pred[f'baseline_{seed}']=p[restore]
            prior=np.mean(p[:,None]<np.array([1,2])[None,:],axis=0)
            for group in GROUPS:
                for variant in lock['methods']:
                    q,detail=risk.calibrate(errors,*distance[group],banks[group],separate,prior,variant)
                    pred[f'{group}_{variant}_{seed}']=risk.predict(p,fold,base,q)[restore]
                    if seed=='real':
                        trace[group+'/'+variant]=dict(estimated=q.tolist(),**detail)
    if verify:
        with np.load(path/'predictions.npz') as stored:
            assert set(pred)==set(stored.files)
            for k,v in pred.items():
                np.testing.assert_array_equal(stored[k],v)
        return
    export(path,'curves.json',dict(source_risk=trace,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**pred)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed local source risks',held,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('held',type=int,choices=(1,4,6))
    arg=a.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
