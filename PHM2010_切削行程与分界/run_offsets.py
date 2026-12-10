"""Retrain the mean branch and late GAN after correcting each cut's low-load reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from incumbent import HERE, SEEDS, Incumbent, arrays, classifier, crossing, decode, ib, prior, score_knots, sensor_summary
from observations import digest
from run_travel import export


def classify(model,table,fold,extra=None):
    margin,p=classifier.original(fold.x,fold.target,table.stage_code.to_numpy(),table.tool.to_numpy(),
                                 model.keys,model.cfg,fold.bias,extra)
    if model.wear_gain:
        h=fold.ref['ht']
        scores=ib.scores(h,margin,p,fold.crossing,model.pair_gain)
        i,j=fold.knots.T
        return decode(h,fold.knots,scores[i,0]+scores[j,1]+model.wear_gain*fold.wear_score)[0]
    if model.pair_gain:
        return crossing.choose(fold.ref,margin,p,fold.crossing,model.pair_gain)[0]
    return p


def run(held,scramble=71814,verify=False):
    model=Incumbent(held)
    corrected=Incumbent(held)
    src=model.src
    path=HERE/'offsets'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'ordered_ramps.json',HERE/'incumbent.py',model.previous/'receipt.json',model.generated/'receipt.json']
    sig={str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready=path/'receipt.json'
    if ready.exists():
        receipt=json.loads(ready.read_text(encoding='utf8'))
        assert receipt['signature']==sig and all(digest(path/k)==v for k,v in receipt['outputs'].items())
        if not verify:
            return
    rfile=HERE/'ordered_ramps.npz'
    assert digest(rfile)==json.loads((HERE/'ordered_ramps.json').read_text(encoding='utf8'))['output']
    with np.load(rfile) as z:
        ref=z['offset'].mean(1)
        shift=np.linalg.norm(z['offset'][:,0]-z['offset'][:,1],axis=1)
        dynamic=z['dynamic_fraction'].mean(1)
    a=np.linalg.norm(model.mu,axis=1)
    trust=1./(1.+(dynamic/.20)**2+(shift/np.maximum(.25*a,.10))**2)
    corrected.mu=corrected.mu-trust[:,None]*ref
    corrected.summary=sensor_summary(corrected.mu,corrected.orders)
    scores=[]
    for tool in sorted(src.tool.unique()):
        donor=src[src.tool==tool]
        valid=src[src.tool!=tool].set_index('signal_row')
        acc=[]
        for m in (model,corrected):
            f=m.fold(donor,valid.index.to_numpy())
            p=classify(m,donor,f)
            acc.append(float(np.mean(p==valid.loc[f.ids,'stage_code'].to_numpy())))
        scores.append(acc)
    cv=np.asarray(scores)
    use=bool(np.all(cv[:,1]-cv[:,0]>=-4/315.-1.e-10) and (cv.mean(0)+cv.min(0))[1]>(cv.mean(0)+cv.min(0))[0])
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),signature=sig,
              source_accuracy=scores,selected_offset=use)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    rows=np.random.default_rng(scramble).permutation(model.test)
    before=model.fold(src,rows,outer=True)
    f=corrected.fold(src,rows,outer=True)
    restore=np.argsort(f.ids)
    orig=np.argsort(before.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    np.testing.assert_array_equal(before.ids[orig],model.test)
    # Only the overall signed-mean measurement is recalibrated. Source narrowband
    # spectrum controls and the original centered fluctuation tensors stay paired.
    _,_,wave=arrays()
    banks=prior.banks_for(src,f.x,held,prior.source_coordinates(src,wave))
    with np.load(prior.HERE/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([d[k] for d in banks[1]]),plan[k])
    out=dict(test=model.test,h=f.ref['ht'][restore])
    generated={}
    logs={}
    with np.load(model.previous/'pred.npz') as old:
        for seed in ('real',*SEEDS):
            p,_,_=model.score(src,before,seed)
            out[f'baseline_{seed}']=p[orig]
            np.testing.assert_array_equal(p[orig],old[f'full_{seed}'])
            fake=None
            if seed!='real':
                anchor,core,spectrum,step,log=prior.head.train_source_generation(f.x,src.stage_code.to_numpy(),model.keys,*banks,seed)
                payload=dict(anchor=anchor,core=core,spectrum=spectrum,step=step)
                filename=f'features_{seed}.npz'
                if verify:
                    with np.load(path/filename) as prev:
                        for k,x in payload.items():
                            np.testing.assert_array_equal(x,prev[k])
                else:
                    np.savez_compressed(path/filename,**payload)
                assert len(anchor)==len(core)=={1:109,4:143,6:129}[held]
                fake=(anchor,core);generated[str(seed)]=digest(path/filename);logs[str(seed)]=log
            new=classify(corrected,src,f,fake)[restore]
            out[f'offset_full_{seed}']=new
            out[f'offset_guard_{seed}']=new if use else p[orig]
    if verify:
        with np.load(path/'predictions.npz') as existing:
            assert set(out)==set(existing.files)
            for k,v in out.items():
                np.testing.assert_array_equal(v,existing[k])
        return
    export(path,'curves.json',dict(generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS},
        retrained_generated=generated,matching_source_endpoint_plan=True,optimizer=logs,
        target_reference_fraction_quantiles=np.quantile(np.linalg.norm(trust[f.ids,None]*ref[f.ids],axis=1)/
            np.maximum(a[f.ids],.1),[.1,.5,.9]).tolist()))
    np.savez_compressed(path/'predictions.npz',**out)
    outputs=['lock.json','curves.json','predictions.npz',*[f'features_{s}.npz' for s in SEEDS]]
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in outputs}))
    print('Retrained signed mean, shared projection and late-only GAN',held,use,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
