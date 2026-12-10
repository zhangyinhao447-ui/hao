"""Calibrate knot inference against source optical labels recomputed on shorter histories."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import history_calibration
from incumbent import HERE, SEEDS, Incumbent
from observations import digest
from run_cohorts import decisions
from run_paths import features
from run_travel import export


NAMES = ['/'.join((group,kernel,str(reg),criterion))
         for group,kernel,reg,criterion in product(('shape','amplitude'),('linear','mixed'),(.002,.035),('stage','curve'))]
NAMES += ['consensus/stage','consensus/curve']
OPTIONS = [('base',0.,0.)]+[(k,a,b) for a,b in ((.5,.5),(2.,2.),(8.,8.),(8.,0.),(0.,8.),(0.,2.),(2.,0.))
                             for k in NAMES]


def run(held, scramble=187253, verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'histories'/f'C{held}'
    path.mkdir(exist_ok=True,parents=True)
    files = [Path(__file__),HERE/'history_calibration.py',HERE/'run_paths.py',HERE/'run_cohorts.py',
             HERE/'engagement.py',HERE/'engagement.json',HERE/'incumbent.py',HERE/'damage.py',HERE/'observations.json',
             HERE/'cross_spectra.json',model.previous/'receipt.json',model.generated/'receipt.json']
    sig = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = path/'receipt.json'
    if ready.exists():
        r = json.loads(ready.read_text(encoding='utf8'))
        assert r['signature'] == sig and all(digest(path/k)==v for k,v in r['outputs'].items())
        if not verify:
            return
    views = features()
    groups = list(views)+['all_force']
    records = {k:[] for k in groups}
    def estimates(train,fold):
        result, details = {}, {}
        for name,x in views.items():
            result[name],details[name] = history_calibration.estimate(x,train,fold.ids,fold.ref)
        force = ['central','central_phase','travel','entry_force','response_force']
        result['all_force'] = {k:np.median([result[g][k] for g in force],axis=0) for k in NAMES}
        return result,details
    for tool in sorted(src.tool.unique()):
        train = src[src.tool==tool]
        valid = src[src.tool!=tool].set_index('signal_row')
        fold = model.fold(train,valid.index.to_numpy())
        p,b,score = model.score(train,fold)
        observed = valid.loc[fold.ids,'stage_code'].to_numpy()
        est,_ = estimates(train,fold)
        for g in groups:
            records[g].append([100*np.mean(decisions(fold,p,b,score,est[g],o)[0]==observed) for o in OPTIONS])
    choice, cv_log = {}, {}
    for g, rows in records.items():
        cv = np.asarray(rows)
        value = .5*(cv.mean(0)+cv.min(0))
        eligible = np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.)
        main = int(eligible[np.argmax(value[eligible])])
        active = 1+int(np.argmax(value[1:]))
        choice[g] = (main,active)
        cv_log[g] = dict(selected=main,nonzero=active,source_accuracy=rows)
    lock = dict(source_rows=src.signal_row.to_list(),source_tools=sorted(map(int,src.tool.unique())),
                options=OPTIONS,signature=sig,selection=cv_log)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    fold = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore],model.test)
    est,details = estimates(src,fold)
    pred = dict(test=model.test,h=fold.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as old:
        for seed in ('real',*SEEDS):
            p,b,score = model.score(src,fold,seed)
            np.testing.assert_array_equal(p[restore],old[f'full_{seed}'])
            pred[f'baseline_{seed}'] = p[restore]
            for g in groups:
                for arm,j in zip(('full','nonzero'),choice[g]):
                    pred[f'{g}_{arm}_{seed}'] = decisions(fold,p,b,score,est[g],OPTIONS[j])[0][restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(check.files)==set(pred)
            for k,v in pred.items():
                np.testing.assert_array_equal(check[k],v)
        return
    export(path,'curves.json',dict(traces=details,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**pred)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed source sub-history fits',held,choice,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(a.held)
