"""Keep source-selected stage sizes; learn residual cut order without target labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import local_order
from incumbent import HERE,SEEDS,Incumbent
from observations import digest
from run_travel import export


PRIMARY = 'ordered_geometry_select'


def scores(model,table,f,phase):
    groups = {}
    src = table.signal_row.to_numpy()
    target = f.ids
    for name,x,z in [
        ('load',model.summary[src],model.summary[target]),
        ('core',f.x,f.target),
        ('phase',np.column_stack((model.mu[src],phase[src])),np.column_stack((model.mu[target],phase[target]))),
        ('combined',np.column_stack((model.summary[src],f.x[:,3:],phase[src])),
                    np.column_stack((model.summary[target],f.target[:,3:],phase[target])))]:
        donor = []
        for t in sorted(table.tool.unique()):
            i = np.flatnonzero(table.tool.to_numpy()==t)
            donor.append((x[i],f.ref['hs'][i],table.wear.to_numpy()[i]))
        groups[name] = local_order.fit(donor,(z,f.ref['ht']))
    result = {'incumbent':f.ref['ht']}
    for name,values in groups.items():
        for mode,delta in values.items():
            for step in (.35,.70,1.):
                result[f'{name}/{mode}/{step}'] = f.ref['ht']+step*delta
    return result


def run(held,scramble=50191,verify=False):
    model=Incumbent(held)
    table=model.src
    dest=HERE/'ordering'/f'C{held}'
    dest.mkdir(exist_ok=True,parents=True)
    parent=HERE/'duration'/f'C{held}'
    files=[Path(__file__),HERE/'local_order.py',HERE/'phase_events.json',HERE/'incumbent.py',parent/'receipt.json',
           model.previous/'receipt.json',model.generated/'receipt.json']
    signature={str(p.relative_to(HERE.parent)):digest(p) for p in files}
    ready=dest/'receipt.json'
    if ready.exists():
        meta=json.loads(ready.read_text(encoding='utf8'))
        assert meta['signature']==signature and all(digest(dest/k)==v for k,v in meta['outputs'].items())
        if not verify:
            return
    before=json.loads((parent/'receipt.json').read_text(encoding='utf8'))
    assert all(digest(parent/k)==v for k,v in before['outputs'].items())
    assert digest(HERE/'phase_events.npz')==json.loads((HERE/'phase_events.json').read_text(encoding='utf8'))['output']
    with np.load(HERE/'phase_events.npz') as data:
        phase=data['force'].mean(1)
    records=[]
    for t in sorted(table.tool.unique()):
        donor=table[table.tool==t]
        valid=table[table.tool!=t].set_index('signal_row')
        f=model.fold(donor,valid.index.to_numpy())
        w=valid.loc[f.ids,'wear'].to_numpy()
        records.append({k:local_order.ordering_loss(z,w) for k,z in scores(model,donor,f,phase).items()})
    key,error=local_order.choose(records)
    lock=dict(source_tools=sorted(map(int,table.tool.unique())),source_rows=table.signal_row.to_list(),signature=signature,
              document_primary=PRIMARY,order_selected_by_optical_pairs=error,fixed_stage_counts=True)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((dest/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(dest,'lock.json',lock)
    f=model.fold(table,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    into=np.argsort(restore)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    order=scores(model,table,f,phase)[key]
    out=dict(test=model.test,h=order[restore])
    with np.load(parent/'predictions.npz') as original:
        for seed in ('real',*SEEDS):
            base=model.score(table,f,seed)[0]
            out[f'baseline_{seed}']=base[restore]
            np.testing.assert_array_equal(base[restore],original[f'baseline_{seed}'])
            for new_name, previous in [(PRIMARY,'extended_geometry_select'),
                 ('ordered_geometry_average','extended_geometry_average'),('ordered_central','central_combined_select')]:
                known=original[f'{previous}_{seed}'][into]
                labels=known if key=='incumbent' else local_order.allocate(known,order,f.ref['ht'],model.mu[f.ids])
                np.testing.assert_array_equal(np.bincount(known,minlength=3),np.bincount(labels,minlength=3))
                out[f'{new_name}_{seed}']=labels[restore]
    if verify:
        with np.load(dest/'predictions.npz') as m:
            assert set(m.files)==set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(v,m[k])
        return
    export(dest,'curves.json',dict(selected_order=key,primary=PRIMARY,
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(dest/'predictions.npz',**out)
    export(dest,'receipt.json',dict(signature=signature,outputs={k:digest(dest/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed fixed-count order correction',held,key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(a.held)
