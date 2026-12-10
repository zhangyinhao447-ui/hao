"""Replay the source-chosen primary classifier and make identical waveforms exchangeable."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import local_order
from incumbent import HERE,SEEDS,Incumbent
from observations import PREPARED,digest
from run_ordering import PRIMARY,scores
from run_travel import export


def group_scores(score,groups):
    _, inverse, count = np.unique(groups,return_inverse=True,return_counts=True)
    # Arithmetic on the single duplicate group is permutation-invariant even
    # if two positions received slightly different smooth neighborhood estimates.
    return (np.bincount(inverse,weights=score)/count)[inverse]


def fixed_counts(labels,score,prior,means,groups):
    counts=np.bincount(labels,minlength=3)
    # The hash only tests waveform equality. All ordering keys are measured
    # values; file names, row numbers, and hash values cannot decide a stage.
    score=group_scores(score,groups)
    prior=group_scores(prior,groups)
    order=np.lexsort((means[:,2],means[:,1],means[:,0],prior,score))
    out=np.empty_like(labels)
    out[order]=np.repeat(np.arange(3),counts)
    for group in np.unique(groups,return_counts=True)[0]:
        if np.ptp(out[groups==group])!=0:
            # A tied group spans a stage cutoff. Fall back to the preceding
            # physical-order classifier, which also keeps each group together.
            out=labels.copy()
            break
    np.testing.assert_array_equal(np.bincount(out,minlength=3),counts)
    assert all(np.ptp(out[groups==g])==0 for g in np.unique(groups))
    return out,score


def run(held,scramble=23961,verify=False):
    model=Incumbent(held)
    src=model.src
    folder=HERE/'confirmation'/f'C{held}'
    folder.mkdir(exist_ok=True,parents=True)
    before=HERE/'duration'/f'C{held}'
    order_run=HERE/'ordering'/f'C{held}'
    files=[Path(__file__),HERE/'run_ordering.py',HERE/'local_order.py',HERE/'phase_events.json',PREPARED/'inputs.json',
           before/'receipt.json',order_run/'receipt.json',model.previous/'receipt.json',model.generated/'receipt.json']
    signature={str(p.relative_to(HERE.parent)):digest(p) for p in files}
    ready=folder/'receipt.json'
    if ready.exists():
        m=json.loads(ready.read_text(encoding='utf8'))
        assert m['signature']==signature and all(digest(folder/k)==v for k,v in m['outputs'].items())
        if not verify:
            return
    for parent in (before,order_run):
        m=json.loads((parent/'receipt.json').read_text(encoding='utf8'))
        assert all(digest(parent/k)==v for k,v in m['outputs'].items())
    assert digest(HERE/'phase_events.npz')==json.loads((HERE/'phase_events.json').read_text(encoding='utf8'))['output']
    with np.load(HERE/'phase_events.npz') as data:
        phase=data['force'].mean(1)
    raw=np.load(PREPARED/'waves.npy',mmap_mode='r')
    wave_group=np.array([hashlib.sha256(v.tobytes(order='C')).hexdigest() for v in raw])
    records=[]
    for donor in sorted(src.tool.unique()):
        train=src[src.tool==donor]
        val=src[src.tool!=donor].set_index('signal_row')
        f=model.fold(train,val.index.to_numpy())
        ys=val.loc[f.ids,'wear'].to_numpy()
        records.append({k:local_order.ordering_loss(group_scores(v,wave_group[f.ids]),ys)
                        for k,v in scores(model,train,f,phase).items()})
    chosen, errors=local_order.choose(records)
    prior_lock=json.loads((order_run/'lock.json').read_text(encoding='utf8'))
    assert prior_lock['document_primary']==PRIMARY
    lock=dict(signature=signature,source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),
              physical_pair_validation=errors,previous_order_model=prior_lock['order_selected_by_optical_pairs']['selected'],
              primary='confirmed_primary',incoming_stage_counts='extended_geometry_select')
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((folder/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(folder,'lock.json',lock)
    f=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    into=np.argsort(restore)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    selected=scores(model,src,f,phase)[chosen]
    result={'test':model.test}
    delta={}
    with np.load(before/'predictions.npz') as duration,np.load(order_run/'predictions.npz') as original:
        for s in ('real',*SEEDS):
            previous=model.score(src,f,s)[0]
            np.testing.assert_array_equal(previous[restore],duration[f'baseline_{s}'])
            result[f'baseline_{s}']=previous[restore]
            population=duration[f'extended_geometry_select_{s}'][into]
            pred,h=fixed_counts(population,selected,f.ref['ht'],model.mu[f.ids],wave_group[f.ids])
            result[f'confirmed_primary_{s}']=pred[restore]
            result['h']=h[restore]
            delta[str(s)]=int(np.sum(pred[restore]!=original[f'{PRIMARY}_{s}']))
    if verify:
        with np.load(folder/'predictions.npz') as m:
            assert set(m.files)==set(result)
            for k,v in result.items():
                np.testing.assert_array_equal(v,m[k])
        return
    export(folder,'curves.json',dict(order_model=chosen,changed_from_locked_primary=delta,unique_central_waves=len(np.unique(wave_group[f.ids])),
                                     generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(folder/'predictions.npz',**result)
    export(folder,'receipt.json',dict(signature=signature,outputs={k:digest(folder/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Confirmed exchangeable primary',held,chosen,delta,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(a.held)
