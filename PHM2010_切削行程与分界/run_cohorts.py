"""Estimate phase durations with separate source-calibrated early and late evidence."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import cohort_timing
import damage
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_travel import export


KEYS=('stable','shrink','contrast')
OPTIONS=[('base',0.,0.)]+[(method,l,r) for l,r in product((0.,.6,2.,8.),repeat=2) if l+r>0 for method in KEYS]


def decisions(f,p,b,score,estimates,opt):
    key,left,right=opt
    if key=='base':return p,b
    scale=.085;delta=(f.knots/len(p)-estimates[key])/scale;penalty=np.sqrt(1+delta**2)-1
    return decode(f.ref['ht'],f.knots,score-left*penalty[:,0]-right*penalty[:,1])


def run(held,scramble=75639,verify=False):
    model=Incumbent(held);src=model.src;path=HERE/'cohorts'/f'C{held}';path.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'cohort_timing.py',HERE/'damage.py',HERE/'incumbent.py',HERE/'observations.json',HERE/'cross_spectra.json',model.previous/'receipt.json',model.generated/'receipt.json'];sig={str(f.relative_to(HERE.parent)):digest(f) for f in files};receipt=path/'receipt.json'
    if receipt.exists():
        r=json.loads(receipt.read_text(encoding='utf8'));assert r['signature']==sig and all(digest(path/f)==v for f,v in r['outputs'].items())
        if not verify:return
    for filename,manifest in [('observations.npy','observations.json'),('cross_spectra.npz','cross_spectra.json')]:
        assert digest(HERE/filename)==json.loads((HERE/manifest).read_text(encoding='utf8'))['output']
    obs=np.load(HERE/'observations.npy',mmap_mode='r')
    with np.load(HERE/'cross_spectra.npz') as z:
        features={'central_force':damage.views(obs,'central'),'travel_force':damage.views(obs,'travel'),'force_phase':z['original_force'],'coupled':z['original_coupled']}
    # Consensus uses a fixed set of same-window force features and the between-location
    # force features. Target vibration and AE are reserved for the coupled arm.
    names=(*features.keys(),'force_consensus');records={k:[] for k in names};source_locations={k:[] for k in names}

    def evidence(table,fold):
        estimates={};quality={}
        for name,x in features.items():estimates[name],quality[name]=cohort_timing.estimate(x,table,fold.ids,fold.ref)
        estimates['force_consensus']={method:np.median([estimates[k][method] for k in ('central_force','travel_force','force_phase')],axis=0) for method in KEYS}
        return estimates,quality

    for tool in sorted(src.tool.unique()):
        train=src[src.tool==tool];valid=src[src.tool!=tool].set_index('signal_row');fold=model.fold(train,valid.index.to_numpy());p,b,score=model.score(train,fold);est,_=evidence(train,fold);truth=valid.loc[fold.ids,'stage_code'].to_numpy()
        for name in names:
            result=[100*np.mean(decisions(fold,p,b,score,est[name],o)[0]==truth) for o in OPTIONS];records[name].append(result)
            source_locations[name].append(dict(known=[float(np.mean(truth<j)) for j in (1,2)],estimate={k:v.tolist() for k,v in est[name].items()}))
    choices={};validation={}
    for name,r in records.items():
        cv=np.stack(r);value=(cv.mean(0)+cv.min(0))/2;eligible=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);main=int(eligible[np.argmax(value[eligible])]);alt=1+int(np.argmax(value[1:]));choices[name]=(main,alt)
        validation[name]=dict(selected=main,nonzero=alt,source_accuracy=cv.tolist(),source_boundary_fractions=source_locations[name])
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_numpy().tolist(),options=OPTIONS,selection=validation,signature=sig)
    if verify:assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:export(path,'lock.json',lock)
    outer=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True);restore=np.argsort(outer.ids);np.testing.assert_array_equal(outer.ids[restore],model.test);est,quality=evidence(src,outer);out=dict(test=model.test,h=outer.ref['ht'][restore]);changes={k:{} for k in names}
    with np.load(model.previous/'pred.npz') as archive:
        for seed in ('real',*SEEDS):
            p,b,score=model.score(src,outer,seed);np.testing.assert_array_equal(p[restore],archive['full_'+str(seed)]);out['baseline_'+str(seed)]=p[restore]
            for name in names:
                for arm,c in zip(('full','nonzero'),choices[name]):
                    new,_=decisions(outer,p,b,score,est[name],OPTIONS[c]);out[f'{name}_{arm}_{seed}']=new[restore]
                    if arm=='full':changes[name][str(seed)]=int(np.sum(new!=p))
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(out)==set(check.files)
            for k,v in out.items():np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(target_fractions={n:{k:v.tolist() for k,v in a.items()} for n,a in est.items()},quality=quality,changes=changes,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}));print('Sealed phase-duration calibration',held,{k:OPTIONS[j[0]] for k,j in choices.items()},changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=(1,4,6));a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
