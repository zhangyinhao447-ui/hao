"""Compare whole-tool and supplementary source-flute optical histories in the same sensor space."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import flute_subhistories as flute
import resolution_calibration as cal
from incumbent import ARCHIVE,HERE,SEEDS,Incumbent
from observations import PREPARED,digest
from run_paths import features
from run_travel import export


GROUPS={'whole':('whole',),'subsets':('subsets','per_flute'),'all_edges':('whole','subsets','per_flute'),
        'center_joint':('central_phase','whole','subsets','per_flute'),
        'entry_joint':('entry_force','response_force','whole','subsets','per_flute')}


def run(held,scramble=71081,verify=False):
    model=Incumbent(held)
    src=model.src
    path=HERE/'flute_histories'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),HERE/'flute_subhistories.py',HERE/'resolution_calibration.py',HERE/'history_calibration.py',
           HERE/'incumbent.py',HERE/'run_paths.py',HERE/'engagement.py',HERE/'engagement.json',HERE/'observations.json',
           HERE/'cross_spectra.json',ARCHIVE/'features/pulses.json',ARCHIVE/'flute_history.py',model.previous/'receipt.json',model.generated/'receipt.json']
    sig={str(f.relative_to(HERE.parent)):digest(f) for f in files}
    rfile=path/'receipt.json'
    if rfile.exists():
        receipt=json.loads(rfile.read_text(encoding='utf8'))
        assert receipt['signature']==sig and all(digest(path/k)==v for k,v in receipt['outputs'].items())
        if not verify:
            return
    fp=ARCHIVE/'features/pulses.npy'
    assert json.loads((ARCHIVE/'features/pulses.json').read_text(encoding='utf8'))['pulses']==digest(fp)
    pulses=np.load(fp,mmap_mode='r')
    widths=pd.read_csv(PREPARED/'cuts.csv',usecols=['signal_row','flute_1','flute_2','flute_3']).set_index('signal_row').loc[src.signal_row]
    assert set(widths.index).isdisjoint(model.test) and np.isfinite(widths.to_numpy()).all()
    obs=features()
    def proposals(source,fold):
        result,perms=flute.estimate(pulses,source,fold.ids,fold.ref,widths.loc[source.signal_row])
        for v in ('central_phase','entry_force','response_force'):
            result[v]=cal.proposals(obs[v],source,fold.ids,fold.ref)
        return {v+'|'+k:a for v,d in result.items() for k,a in d.items()},perms
    source_risks=[]
    step=[]
    for d in sorted(src.tool.unique()):
        donor=src[src.tool==d]
        valid=src[src.tool!=d].set_index('signal_row')
        f=model.fold(donor,valid.index.to_numpy())
        p,_,_=model.score(donor,f)
        data,_=proposals(donor,f)
        source_risks.append(cal.risk_table(p,f.ref,valid.loc[f.ids],data))
        step.append(float(np.min(np.diff(np.unique(f.knots[:,0]))))/len(p))
    assert step[0]==step[1]
    selection,details={},{}
    for name,keys in GROUPS.items():
        selection[name],details[name]=cal.learn(source_risks,keys,step[0])
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),
              source_optical_rows=widths.index.to_list(),source_decisions=details,signature=sig)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    f=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    data,assignment=proposals(src,f)
    pred=dict(test=model.test,h=f.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as base:
        for seed in ('real',*SEEDS):
            p,_,score=model.score(src,f,seed)
            np.testing.assert_array_equal(p[restore],base[f'full_{seed}'])
            pred[f'baseline_{seed}']=p[restore]
            for name,o in selection.items():
                for variant,v in o.items():
                    pred[f'{name}_{variant}_{seed}']=cal.classify(f,p,score,data,v)[restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(pred)==set(check.files)
            for k,v in pred.items():
                np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(correspondence=assignment,full_history_estimates={k:v[0].tolist() for k,v in data.items()},
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**pred)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed measured flute-histories',held,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('held',type=int,choices=(1,4,6))
    arg=a.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
