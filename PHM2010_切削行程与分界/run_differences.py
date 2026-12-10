"""Fit the measured between-tool wear contrast conditional on matching progress."""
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
from ordinal import reference
from run_travel import export
from shape_bridge import derived


ARMS={'central_force':('central','force'),'travel_force':('travel','force'),'contrast_force':('contrast','force'),'travel_vibration_ae':('travel','extra')}
SETTINGS=[(spec,loss) for spec in match.SETTINGS for loss in ('geometry','level','mixed')]
CHOICES=[(-1,0.)]+[(k,gain) for gain in (.6,2.,8.) for k in range(len(SETTINGS))]


def source_order(model,src):
    rows=src.signal_row.to_numpy();ref_data=model.summary[rows];domains=src.tool.to_numpy()
    dummy=ref_data[domains==domains[0]]
    r=reference(ref_data,dummy,domains,src.stage_code.to_numpy(),src.wear.to_numpy())
    if model.route=='boundary_calibrated':r=derived(ref_data,dummy,src,r)
    return r['hs'],r['source_rows']


def choose(fold,p,b,base,surfaces,method):
    k,gain=method
    return (p,b) if k<0 else decode(fold.ref['ht'],fold.knots,base+gain*surfaces[k])


def build(curves,limits,sort,index=None):
    out={}
    for spec in match.SETTINGS:
        seq=curves[spec] if index is None else curves[spec][index]
        out[spec]=match.surface(seq[sort],limits[spec])
    return [out[spec][loss] for spec,loss in SETTINGS]


def run(held,scramble=10893,verify=False):
    model=Incumbent(held);src=model.src;root=HERE/'differences'/f'C{held}';root.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'matched_progress.py',HERE/'damage.py',HERE/'incumbent.py',HERE/'observations.json',model.previous/'receipt.json',model.generated/'receipt.json']
    sig={str(f.relative_to(HERE.parent)):digest(f) for f in files};receipt=root/'receipt.json'
    if receipt.exists():
        r=json.loads(receipt.read_text(encoding='utf8'));assert r['signature']==sig and all(digest(root/f)==v for f,v in r['outputs'].items())
        if not verify:return
    meta=json.loads((HERE/'observations.json').read_text(encoding='utf8'));assert meta['output']==digest(HERE/'observations.npy')
    obs=np.load(HERE/'observations.npy',mmap_mode='r');features={k:damage.views(obs,*v) for k,v in ARMS.items()}
    rows=src.signal_row.to_numpy();wear=src.wear.to_numpy();labels=src.stage_code.to_numpy();hs,groups=source_order(model,src);validations=[]
    for g in groups:
        val=src.iloc[g];tool=val.tool.iloc[0];train=src[src.tool!=tool];fold=model.fold(train,val.signal_row.to_numpy());m,b,base=model.score(train,fold)
        loc=pd.Index(val.signal_row).get_indexer(fold.ids);assert np.min(loc)>=0
        validations.append((fold,m,b,base,loc,val.stage_code.to_numpy()[loc]))
    locks={};record={}
    for name,x in features.items():
        cv,qs,quality=match.out_of_block(x[rows],groups,hs,wear,labels);rec=[]
        for i,(fold,m,b,base,loc,truth) in enumerate(validations):
            limits={k:v[i] for k,v in qs.items()};s=build(cv[i],limits,np.argsort(fold.ref['ht'],kind='stable'),loc)
            rec.append([100*np.mean(choose(fold,m,b,base,s,o)[0]==truth) for o in CHOICES])
        rec=np.stack(rec);objective=.5*(rec.mean(0)+rec.min(0));keep=np.flatnonzero((rec-rec[:,[0]]).min(0)>=-1.)
        main=int(keep[np.argmax(objective[keep])]);nonzero=1+int(np.argmax(objective[1:]));opt=min(quality,key=quality.get)
        optical=[j for j,(k,_) in enumerate(CHOICES) if k>=0 and SETTINGS[k]==(opt,'geometry')];di=int(optical[np.argmax(objective[optical])])
        locks[name]=(main,nonzero,di);record[name]=dict(selected=main,nonzero=nonzero,by_optical_quality=di,source_cv=rec.tolist(),optical_cv_error={'/'.join(k):v for k,v in quality.items()})
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=rows.astype(int).tolist(),source_validation='reciprocal classification with blocked prediction of between-source wear differences; 21-rank blocks, 8-rank gap on either side',settings=SETTINGS,choices=CHOICES,selection=record,signature=sig)
    if verify:assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((root/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:export(root,'lock.json',lock)
    outer=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True);np.testing.assert_allclose(outer.ref['hs'],hs,atol=1e-9,rtol=0);reorder=np.argsort(outer.ids);np.testing.assert_array_equal(outer.ids[reorder],model.test)
    evidence={};trace={};changes={};out=dict(test=model.test,h=outer.ref['ht'][reorder])
    for name,x in features.items():
        curves,q=match.target_curves(x,rows,outer.ids,outer.ref,wear,labels);evidence[name]=build(curves,q,np.arange(len(outer.ids)))
        trace[name]={'/'.join(k):v.tolist() for k,v in curves.items()};changes[name]={}
    with np.load(model.previous/'pred.npz') as archived:
        for seed in ('real',*SEEDS):
            p,b,base=model.score(src,outer,seed);np.testing.assert_array_equal(archived[f'full_{seed}'],p[reorder]);out[f'baseline_{seed}']=p[reorder]
            for name in ARMS:
                for arm,j in zip(('full','nonzero','optical'),locks[name]):
                    pred,_=choose(outer,p,b,base,evidence[name],CHOICES[j]);out[f'{name}_{arm}_{seed}']=pred[reorder]
                    if arm=='full':changes[name][str(seed)]=int(np.sum(pred!=p))
    if verify:
        with np.load(root/'predictions.npz') as stored:
            assert set(out)==set(stored.files)
            for k,v in out.items():np.testing.assert_array_equal(v,stored[k])
        return
    export(root,'curves.json',dict(calibration=trace,changes=changes,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'predictions.npz',**out)
    export(root,'receipt.json',dict(signature=sig,outputs={k:digest(root/k) for k in ('predictions.npz','lock.json','curves.json')}))
    print('Locked between-tool differences',held,{k:CHOICES[j[0]] for k,j in locks.items()},changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=(1,4,6));a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
