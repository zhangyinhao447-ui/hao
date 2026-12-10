"""Compare continuous measured loading with amplitude matching throughout a cut edge."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import resolution_calibration as cal
from incumbent import HERE,SEEDS,Incumbent
from observations import digest
from run_paths import features
from run_travel import export


GROUPS={'amplitude':('entry_force','response_force'),'ramp':('levels','response'),
        'combined':('entry_force','response_force','levels','response'),'corrected':('corrected',)}


def run(held,scramble=83506,verify=False):
    model=Incumbent(held)
    src=model.src
    path=HERE/'ramps'/f'C{held}'
    path.mkdir(exist_ok=True,parents=True)
    parent=HERE/'resolution'/f'C{held}'
    files=[Path(__file__),HERE/'ordered_ramps.json',HERE/'incumbent.py',HERE/'run_paths.py',HERE/'resolution_calibration.py',
           HERE/'history_calibration.py',HERE/'engagement.json',parent/'receipt.json',model.previous/'receipt.json',model.generated/'receipt.json']
    signature={str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready=path/'receipt.json'
    if ready.exists():
        receipt=json.loads(ready.read_text(encoding='utf8'))
        assert receipt['signature']==signature and all(digest(path/k)==v for k,v in receipt['outputs'].items())
        if not verify:
            return
    assert digest(HERE/'ordered_ramps.npz')==json.loads((HERE/'ordered_ramps.json').read_text(encoding='utf8'))['output']
    original=features()
    views={k:original[k] for k in ('entry_force','response_force')}
    with np.load(HERE/'ordered_ramps.npz') as raw:
        views.update({k:raw[k] for k in ('levels','response','corrected')})
    def proposals(table,f):
        return {v+'|'+k:z for v,x in views.items() for k,z in cal.proposals(x,table,f.ids,f.ref).items()}
    validation=[];widths=[]
    for d in sorted(src.tool.unique()):
        donor=src[src.tool==d]
        valid=src[src.tool!=d].set_index('signal_row')
        f=model.fold(donor,valid.index.to_numpy())
        p,_,_=model.score(donor,f)
        evidence=proposals(donor,f)
        validation.append(cal.risk_table(p,f.ref,valid.loc[f.ids],evidence))
        widths.append(float(np.min(np.diff(np.unique(f.knots[:,0]))))/len(p))
    assert widths[0]==widths[1]
    selected,details={},{}
    for group,keys in GROUPS.items():
        opts,report=cal.learn(validation,keys,widths[0])
        selected[group]={k:opts[k] for k in ('resolution','risk_average')}
        details[group]={k:report[k] for k in selected[group]}
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),
              source_decisions=details,signature=signature)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    f=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    bank=proposals(src,f)
    pred=dict(test=model.test,h=f.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as previous,np.load(parent/'predictions.npz') as matched:
        for seed in ('real',*SEEDS):
            p,_,score=model.score(src,f,seed)
            pred[f'baseline_{seed}']=p[restore]
            np.testing.assert_array_equal(pred[f'baseline_{seed}'],previous[f'full_{seed}'])
            for group,choices in selected.items():
                for mode,opt in choices.items():
                    q=cal.classify(f,p,score,bank,opt)[restore]
                    pred[f'{group}_{mode}_{seed}']=q
                    if group=='amplitude':
                        np.testing.assert_array_equal(q,matched[f'entry_{mode}_{seed}'])
    if verify:
        with np.load(path/'predictions.npz') as old:
            assert set(pred)==set(old.files)
            for k,v in pred.items():
                np.testing.assert_array_equal(v,old[k])
        return
    export(path,'curves.json',dict(full_history_estimates={k:v[0].tolist() for k,v in bank.items()},
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**pred)
    export(path,'receipt.json',dict(signature=signature,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed independent ramp measurement',held,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('held',type=int,choices=(1,4,6))
    args=a.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
