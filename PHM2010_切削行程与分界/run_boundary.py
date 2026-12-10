"""Calibrate evidence for each optical bend and combine independently supported sensors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import boundary_supervision as supervised
import resolution_calibration as cal
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_paths import features
from run_travel import export


MODULES = {'event': ('event_force',), 'edge': ('entry_force','response_force')}
METHODS = ('shared', 'per_boundary', 'partial')


def proposed(rule, bank, prior):
    keys, weight = rule
    options = np.stack([prior if k == 'base' else (1.-mix)*prior + mix*bank[k][0] for k, mix in keys])
    return np.sum(weight*options, axis=0), 1.-weight[0]


def assignment(fold, p, base, bank, chosen, supports, mode):
    n = len(p)
    prior = np.mean(p[:,None] < np.array([1,2]), axis=0)
    loc = []
    credibility = []
    positive = []
    for group, rule in chosen.items():
        value, active = proposed(rule, bank, prior)
        loc.append(value)
        positive.append(active)
        response = np.mean([supports[v] for v in MODULES[group]],axis=0)
        def value_at(q):
            pos = np.clip(np.rint(q*n).astype(int),0,n-1)
            return response[pos, np.arange(2)]
        credibility.append(np.clip(value_at(value)-value_at(prior),-4.,4.))
    loc, active, score = map(np.stack,(loc,positive,credibility))
    confidence = active * (np.exp(.5*score) if mode == 'physical' else np.ones_like(score))
    norm = confidence.sum(0)
    weights = confidence/np.maximum(norm,1.e-8)
    dest = np.where(norm > 1.e-8, np.sum(weights*loc,axis=0), prior)
    if np.allclose(dest, prior):
        return p
    distance = np.sum((fold.knots-n*dest)**2,axis=1)
    preference = (base-base.min())/max(np.ptp(base),1.e-6)
    return decode(fold.ref['ht'],fold.knots,-distance+1.e-7*preference)[0]


def run(held, scramble=51512, verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'boundary'/f'C{held}'
    path.mkdir(exist_ok=True,parents=True)
    parent = HERE/'events'/f'C{held}'
    files = [Path(__file__),HERE/'boundary_supervision.py',HERE/'phase_events.json',HERE/'engagement.json',
             HERE/'cross_spectra.json',HERE/'observations.json',HERE/'run_paths.py',HERE/'incumbent.py',HERE/'history_calibration.py',
             HERE/'resolution_calibration.py',parent/'receipt.json',model.previous/'receipt.json',model.generated/'receipt.json']
    signature = {str(p.relative_to(HERE.parent)):digest(p) for p in files}
    ready = path/'receipt.json'
    if ready.exists():
        meta = json.loads(ready.read_text(encoding='utf8'))
        assert meta['signature'] == signature and all(digest(path/k)==v for k,v in meta['outputs'].items())
        if not verify:
            return
    assert digest(HERE/'phase_events.npz') == json.loads((HERE/'phase_events.json').read_text(encoding='utf8'))['output']
    edges = features()
    views = {k:edges[k] for k in MODULES['edge']}
    with np.load(HERE/'phase_events.npz') as events:
        views['event_force'] = events['force']
    def estimate(table,f):
        data = {m:{} for m in METHODS}
        for v,x in views.items():
            data['shared'].update({v+'|'+k:z for k,z in cal.proposals(x,table,f.ids,f.ref).items()})
            for k,z in supervised.proposals(x,table,f.ids,f.ref).items():
                method, config = k.split('/',1)
                data[method][v+'|'+config] = z
        return data
    records = {m:[] for m in METHODS}
    for donor in sorted(src.tool.unique()):
        trained = src[src.tool==donor]
        valid = src[src.tool!=donor].set_index('signal_row')
        f = model.fold(trained,valid.index.to_numpy())
        p = model.score(trained,f)[0]
        for m,candidates in estimate(trained,f).items():
            records[m].append(cal.risk_table(p,f.ref,valid.loc[f.ids],candidates))
    rules, log = {},{}
    for method in METHODS:
        rules[method] = {}
        for group,names in MODULES.items():
            choices, details = cal.learn(records[method],names,4/315)
            rules[method][group] = choices['resolution']
            log[method+'/'+group] = details['resolution']
    lock = dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),signature=signature,
                source_risks=log)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    f = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    estimates = estimate(src,f)
    supports = {v:supervised.support(x,src,f) for v,x in views.items()}
    out = dict(test=model.test,h=f.ref['ht'][restore])
    with np.load(parent/'predictions.npz') as previous:
        for seed in ('real',*SEEDS):
            p,_,base = model.score(src,f,seed)
            np.testing.assert_array_equal(p[restore],previous[f'baseline_{seed}'])
            out[f'baseline_{seed}'] = p[restore]
            for method, chosen in rules.items():
                for group,rule in chosen.items():
                    q = cal.classify(f,p,base,estimates[method],rule)[restore]
                    out[f'{method}_{group}_{seed}'] = q
                    if method == 'shared':
                        control = 'event_force' if group=='event' else 'entry_control'
                        np.testing.assert_array_equal(q,previous[f'{control}_resolution_{seed}'])
                for mode in ('active','physical'):
                    q = assignment(f,p,base,estimates[method],chosen,supports,mode)
                    out[f'{method}_{mode}_{seed}'] = q[restore]
    if verify:
        with np.load(path/'predictions.npz') as stored:
            assert set(stored.files)==set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(v,stored[k])
        return
    export(path,'curves.json',dict(optical_estimates={m:{k:z[0].tolist() for k,z in data.items()} for m,data in estimates.items()},
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=signature,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed boundary-specific source supervision',held,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
