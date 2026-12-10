"""Assess mechanical response in the same cut interval under matched source-only calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import damage
import matched_progress as match
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_differences import source_order
from run_travel import export


SIGNALS=('original_force','native_force','original_coupled','native_coupled')
CONTRAST=(('shared_scale','fraction','local'),('tool_scale','fraction','ridge'))
KEYS=('dose_bends','dose_relative','difference_local','difference_ridge','consensus')
OPTIONS=[(-1,0.)]+[(i,s) for s in (.6,2.,8.,16.) for i in range(len(KEYS))]


def merge(levels,curves,limits,order):
    combined=[levels['bend/0.35'],levels['relative/0.35']]
    for spec in CONTRAST:combined.append(match.surface(curves[spec][order],limits[spec])['mixed'])
    combined.append(np.median(combined,axis=0));return combined


def decide(f,p,b,raw,signal,method):
    k,weight=method
    return (p,b) if k<0 else decode(f.ref['ht'],f.knots,raw+weight*signal[k])


def run(held,scramble=83425,verify=False):
    model=Incumbent(held);src=model.src;path=HERE/'spectra'/f'C{held}';path.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'spectral_response.py',HERE/'cross_spectra.json',HERE/'damage.py',HERE/'matched_progress.py',HERE/'incumbent.py',HERE/'run_differences.py',model.generated/'receipt.json',model.previous/'receipt.json'];sig={str(f.relative_to(HERE.parent)):digest(f) for f in files};sealed=path/'receipt.json'
    if sealed.exists():
        rec=json.loads(sealed.read_text(encoding='utf8'));assert rec['signature']==sig and all(digest(path/f)==v for f,v in rec['outputs'].items())
        if not verify:return
    assert digest(HERE/'cross_spectra.npz')==json.loads((HERE/'cross_spectra.json').read_text(encoding='utf8'))['output']
    with np.load(HERE/'cross_spectra.npz') as stored:features={n:stored[n] for n in SIGNALS}
    rows=src.signal_row.to_numpy();w=src.wear.to_numpy();y=src.stage_code.to_numpy();hs,groups=source_order(model,src);sets=[]
    for g in groups:
        valid=src.iloc[g];donor=src[src.tool!=valid.tool.iloc[0]];fold=model.fold(donor,valid.signal_row.to_numpy());p,b,base=model.score(donor,fold);index=pd.Index(valid.signal_row).get_indexer(fold.ids)
        sets.append((donor,fold,p,b,base,index,valid.stage_code.to_numpy()[index]))
    choices={};validation={}
    for name,x in features.items():
        curves,qs,quality=match.out_of_block(x[rows],groups,hs,w,y);scores=[]
        for j,(donor,fold,p,b,raw,idx,truth) in enumerate(sets):
            level,_=damage.estimate(x,donor,fold.ids,fold.ref);order=idx[np.argsort(fold.ref['ht'],kind='stable')]
            evidence=merge(level,curves[j],{k:v[j] for k,v in qs.items()},order)
            scores.append([100*(decide(fold,p,b,raw,evidence,o)[0]==truth).mean() for o in OPTIONS])
        v=np.stack(scores);utility=(v.mean(0)+v.min(0))/2;eligible=np.flatnonzero((v-v[:,[0]]).min(0)>=-1.)
        main=int(eligible[np.argmax(utility[eligible])]);alternate=int(1+np.argmax(utility[1:]));choices[name]=(main,alternate);validation[name]=dict(chosen=main,nonzero=alternate,source_accuracy=v.tolist())
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=rows.tolist(),inputs=list(SIGNALS),keys=KEYS,options=OPTIONS,selection=validation,signature=sig)
    if verify:assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:export(path,'lock.json',lock)
    fold=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True);restore=np.argsort(fold.ids);np.testing.assert_array_equal(fold.ids[restore],model.test);np.testing.assert_allclose(fold.ref['hs'],hs,rtol=0,atol=1e-9)
    evidence={};peaks={};changes={}
    for name,x in features.items():
        level,_=damage.estimate(x,src,fold.ids,fold.ref);curves,qs=match.target_curves(x,rows,fold.ids,fold.ref,w,y);surfaces=merge(level,curves,qs,np.arange(len(fold.ids)));evidence[name]=surfaces;changes[name]={};peaks[name]={k:fold.knots[np.argmax(v)].tolist() for k,v in zip(KEYS,surfaces)}
    out=dict(test=model.test,h=fold.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as archive:
        for seed in ('real',*SEEDS):
            p,b,raw=model.score(src,fold,seed);np.testing.assert_array_equal(p[restore],archive[f'full_{seed}']);out[f'baseline_{seed}']=p[restore]
            for family in SIGNALS:
                for name,c in zip(('full','nonzero'),choices[family]):
                    result,_=decide(fold,p,b,raw,evidence[family],OPTIONS[c]);out[f'{family}_{name}_{seed}']=result[restore]
                    if name=='full':changes[family][str(seed)]=int(np.sum(result!=p))
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(out)==set(check.files)
            for k,v in out.items():np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(peaks=peaks,changes=changes,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}));print('Sealed mechanical-response readout',held,choices,changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=(1,4,6));a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
