"""Fit the amount of stage correction on measured, reciprocal donor evidence."""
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
from run_localization import GROUPS
from run_travel import export


def run(held,scramble=62164,verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'resolution'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    files = [Path(__file__),HERE/'resolution_calibration.py',HERE/'history_calibration.py',HERE/'run_localization.py',
             HERE/'incumbent.py',HERE/'run_paths.py',HERE/'engagement.py',HERE/'engagement.json',
             HERE/'observations.json',HERE/'cross_spectra.json',model.previous/'receipt.json',model.generated/'receipt.json']
    sig = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = path/'receipt.json'
    if ready.exists():
        receipt = json.loads(ready.read_text(encoding='utf8'))
        assert receipt['signature']==sig and all(digest(path/k)==v for k,v in receipt['outputs'].items())
        if not verify:
            return
    views = features()
    def proposals(table,fold):
        return {v+'|'+k:z for v,x in views.items() for k,z in cal.proposals(x,table,fold.ids,fold.ref).items()}
    records = []
    widths = []
    for d in sorted(src.tool.unique()):
        donor = src[src.tool==d]
        valid = src[src.tool!=d].set_index('signal_row')
        f = model.fold(donor,valid.index.to_numpy())
        p,_,_ = model.score(donor,f)
        bank = proposals(donor,f)
        records.append(cal.risk_table(p,f.ref,valid.loc[f.ids],bank))
        positions = np.unique(f.knots[:,0])
        widths.append(float(np.min(np.diff(positions)))/len(p))
    assert widths[0]==widths[1]
    selection,info = {},{}
    for group,keys in GROUPS.items():
        selection[group],info[group] = cal.learn(records,keys,widths[0])
    lock = dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),signature=sig,
                source_optical_grid_fraction=widths[0],source_decisions=info)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    outer = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(outer.ids)
    np.testing.assert_array_equal(outer.ids[restore],model.test)
    estimates = proposals(src,outer)
    out = dict(test=model.test,h=outer.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as previous:
        for seed in ('real',*SEEDS):
            p,_,score = model.score(src,outer,seed)
            np.testing.assert_array_equal(p[restore],previous[f'full_{seed}'])
            out[f'baseline_{seed}'] = p[restore]
            for group,settings in selection.items():
                for name,opt in settings.items():
                    out[f'{group}_{name}_{seed}'] = cal.classify(outer,p,score,estimates,opt)[restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(check.files)==set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(full_history_estimates={k:v[0].tolist() for k,v in estimates.items()},
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed source resolution model',held,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    arg = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
