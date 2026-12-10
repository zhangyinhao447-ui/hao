"""Use source labels to evaluate models provisionally trained on anonymous target signals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import history_calibration
import reverse_validation as reverse
from incumbent import HERE,SEEDS,Incumbent,decode
from observations import digest
from run_localization import GROUPS,choose,decision
from run_paths import features
from run_travel import export


def add_history(f,p,score,positions,opt):
    key,l,r = opt
    if not (l or r):
        return p,score
    delta = (f.knots/len(p)-positions[key])/.085
    new = score-(np.sqrt(1.+delta**2)-1.)@np.array([l,r])
    return decode(f.ref['ht'],f.knots,new)[0],new


def run(held,scramble=70529,verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'reverse'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    hpath = HERE/'histories'/f'C{held}'
    hreceipt = json.loads((hpath/'receipt.json').read_text(encoding='utf8'))
    assert all(digest(hpath/k)==v for k,v in hreceipt['outputs'].items())
    hlock = json.loads((hpath/'lock.json').read_text(encoding='utf8'))
    files = [Path(__file__),HERE/'reverse_validation.py',HERE/'cohort_timing.py',HERE/'run_localization.py',HERE/'incumbent.py',
             HERE/'history_calibration.py',HERE/'run_paths.py',HERE/'engagement.py',HERE/'engagement.json',HERE/'observations.json',
             HERE/'cross_spectra.json',hpath/'receipt.json',model.previous/'receipt.json',model.generated/'receipt.json']
    signature = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = path/'receipt.json'
    if ready.exists():
        receipt = json.loads(ready.read_text(encoding='utf8'))
        assert receipt['signature']==signature and all(digest(path/k)==v for k,v in receipt['outputs'].items())
        if not verify:
            return
    views = features()
    def evidence(train,f):
        individual,traces = {},{}
        for name,x in views.items():
            individual[name],traces[name] = reverse.estimate(x,train,f.ids,f.ref)
        combined = {g:{k:np.median([individual[v][k] for v in members],axis=0) for k in individual[members[0]]}
                    for g,members in GROUPS.items()}
        return combined,traces
    options = hlock['options']
    history_selection = hlock['selection']['central_phase']
    cv = np.array(history_selection['source_accuracy'])
    inner = {g:[] for g in GROUPS}
    for i,d in enumerate(sorted(src.tool.unique())):
        donor = src[src.tool==d]
        valid = src[src.tool!=d].set_index('signal_row')
        f = model.fold(donor,valid.index.to_numpy())
        p,_,base = model.score(donor,f)
        selected = int(np.argmax(cv[1-i]))
        loc,_ = history_calibration.estimate(views['central_phase'],donor,f.ids,f.ref)
        p,base = add_history(f,p,base,loc,options[selected])
        s,_ = evidence(donor,f)
        for g in GROUPS:
            inner[g].append((f,p,base,valid.loc[f.ids,'stage_code'].to_numpy(),s[g]))
    choices,trace = {},{}
    for g,r in inner.items():
        choices[g],trace[g] = choose(r,list(r[0][-1]))
    lock = dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),signature=signature,
                source_selection=trace,choices=choices)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    f = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    surfaces,traces = evidence(src,f)
    loc,_ = history_calibration.estimate(views['central_phase'],src,f.ids,f.ref)
    out = dict(test=model.test,h=f.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as baseline,np.load(hpath/'predictions.npz') as before:
        for seed in ('real',*SEEDS):
            p,_,score = model.score(src,f,seed)
            np.testing.assert_array_equal(p[restore],baseline[f'full_{seed}'])
            out[f'baseline_{seed}'] = p[restore]
            p,score = add_history(f,p,score,loc,options[history_selection['selected']])
            np.testing.assert_array_equal(p[restore],before[f'central_phase_full_{seed}'])
            out[f'historical_{seed}'] = p[restore]
            for g,options_for_g in choices.items():
                for j,name in enumerate(('full','nonzero')):
                    out[f'{g}_{name}_{seed}'] = decision(f,p,score,surfaces[g],[v[j] for v in options_for_g])[restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(out)==set(check.files)
            for k,v in out.items():
                np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(reverse_source_risk_minimizers=traces,
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=signature,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed source reverse validation',held,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    arg = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
