"""Select the trajectory model using two measured source tools, then seal target predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import damage
from incumbent import ARCHIVE, HERE, SEEDS, Incumbent, decode, prior
from observations import digest


ARMS={'central_force':('central','force'),'travel_force':('travel','force'),
      'contrast_force':('contrast','force'),'travel_vibration_ae':('travel','extra')}
OPTIONS=[('incumbent',0.)]+[(f'{criterion}/{reg}',gain) for gain in (.5,2.,8.)
    for criterion in ('bend','relative','combined') for reg in (.06,.35)]


def export(folder,name,obj):
    (folder/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def decide(fold,prior_pred,prior_bounds,base,model,option):
    key,amount=option
    return (prior_pred,prior_bounds) if not amount else decode(fold.ref['ht'],fold.knots,base+amount*model[key])


def run(held,scramble=49827,verify=False):
    model=Incumbent(held);records=model.src;destination=HERE/f'C{held}';destination.mkdir(parents=True,exist_ok=True)
    scripts=[Path(__file__),HERE/'damage.py',HERE/'incumbent.py',HERE/'observations.json',model.previous/'receipt.json',model.generated/'receipt.json']
    sig={str(f.relative_to(HERE.parent)):digest(f) for f in scripts};out_names=('lock.json','curves.json','predictions.npz')
    sealed=destination/'receipt.json'
    if sealed.exists():
        previous=json.loads(sealed.read_text(encoding='utf8'));assert previous['signature']==sig and all(digest(destination/f)==v for f,v in previous['outputs'].items())
        if not verify:return
    meta=json.loads((HERE/'observations.json').read_text(encoding='utf8'));assert meta['output']==digest(HERE/'observations.npy') and meta['reference_center_identical']
    data=np.load(HERE/'observations.npy',mmap_mode='r');inputs={name:damage.views(data,*config) for name,config in ARMS.items()}
    source_validation={name:[] for name in ARMS};source_ids=[]
    for k in sorted(records.tool.unique()):
        source=records[records.tool==k];val=records[records.tool!=k].set_index('signal_row');fold=model.fold(source,val.index.to_numpy());p,b,base=model.score(source,fold)
        truth=val.loc[fold.ids,'stage_code'].to_numpy();source_ids.append(int(k))
        for name,x in inputs.items():
            score,_=damage.estimate(x,source,fold.ids,fold.ref)
            values=[100*np.mean(decide(fold,p,b,base,score,o)[0]==truth) for o in OPTIONS];source_validation[name].append(values)
    choices={};record={}
    for name,rows in source_validation.items():
        cv=np.stack(rows);utility=.5*cv.mean(0)+.5*cv.min(0);eligible=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.)
        main=int(eligible[np.argmax(utility[eligible])]);always=1+int(np.argmax(utility[1:]));choices[name]=(main,always)
        record[name]=dict(selected=main,nonzero=always,cv=rows)
    lock=dict(source_tools=source_ids,source_rows=records.signal_row.astype(int).tolist(),options=OPTIONS,selection=record,signature=sig)
    if verify:assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((destination/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:export(destination,'lock.json',lock)
    fold=model.fold(records,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(fold.ids);np.testing.assert_array_equal(fold.ids[restore],model.test)
    evidence={};trace={};out=dict(test=model.test,h=fold.ref['ht'][restore]);changed={name:{} for name in ARMS}
    for name,x in inputs.items():
        evidence[name],trace[name]=damage.estimate(x,records,fold.ids,fold.ref)
    with np.load(model.previous/'pred.npz') as archive:
        for seed in ('real',*SEEDS):
            p,b,base=model.score(records,fold,seed);np.testing.assert_array_equal(p[restore],archive[f'full_{seed}']);out[f'baseline_{seed}']=p[restore]
            for name in ARMS:
                main,always=choices[name];new,_=decide(fold,p,b,base,evidence[name],OPTIONS[main]);alternative,_=decide(fold,p,b,base,evidence[name],OPTIONS[always]);out[f'{name}_full_{seed}']=new[restore];out[f'{name}_nonzero_{seed}']=alternative[restore];changed[name][str(seed)]=int(np.sum(new!=p))
    if verify:
        with np.load(destination/'predictions.npz') as stored:
            assert set(stored.files)==set(out)
            for k,v in out.items():np.testing.assert_array_equal(v,stored[k])
        return
    export(destination,'curves.json',dict(calibration=trace,changes=changed,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(destination/'predictions.npz',**out);export(destination,'receipt.json',dict(signature=sig,outputs={k:digest(destination/k) for k in out_names}))
    print('Locked',held,{k:OPTIONS[pair[0]] for k,pair in choices.items()},'changed',changed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=(1,4,6));a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
