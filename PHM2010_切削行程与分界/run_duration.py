"""Keep the accepted early landmark fixed and calibrate only the following transition."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import resolution_calibration as cal
import stage_duration
from incumbent import HERE, SEEDS, Incumbent
from observations import digest
from run_paths import features
from run_travel import export


def fractions(p):
    return np.mean(p[:,None] < np.array([1,2]),axis=0)


def scenarios(prior, early, late):
    # Exercise the incoming head over its measured source uncertainty, using
    # predictions from a different donor. The held donor's truth only scores it.
    e = np.stack([v[0] for v in early.values()])[:,0]
    l = np.stack([v[0] for v in late.values()])[:,1]
    def alternatives(x, baseline):
        mixtures = np.concatenate([s*x+(1.-s)*baseline for s in cal.MIX])
        return np.quantile(mixtures,[.12,.5,.88])
    first, last = np.meshgrid(alternatives(e,prior[0]),alternatives(l,prior[1]),indexing='ij')
    first = np.clip(np.r_[prior[0],first.ravel()],40/315.,1.-80/315.)
    last = np.clip(np.r_[prior[1],last.ravel()],first+40/315.,1.-40/315.)
    return first,last


def assign(f,first_stage,late):
    # Preserve the accepted first-stage decision, including groups with equal sensor
    # scores. Only choose a new middle/late boundary above the accepted early group.
    n = len(first_stage)
    rank = np.sort(f.ref['ht'])
    first_count = int(np.sum(first_stage == 0))
    locations = np.unique(f.knots[:,1])
    accepted = locations[locations >= first_count + 40]
    if not len(accepted):
        return first_stage
    second = accepted[np.argmin(abs(accepted-n*late))]
    threshold = (rank[second-1]+rank[second])*.5
    out = np.where(first_stage == 0,0,np.where(f.ref['ht'] < threshold,1,2))
    assert np.array_equal(out==0,first_stage==0)
    return out


def run(held,scramble=83213,verify=False):
    model = Incumbent(held)
    table = model.src
    dest = HERE/'duration'/f'C{held}'
    dest.mkdir(exist_ok=True,parents=True)
    parent = HERE/'events'/f'C{held}'
    files = [Path(__file__),HERE/'stage_duration.py',HERE/'history_calibration.py',HERE/'run_paths.py',
             HERE/'incumbent.py',HERE/'resolution_calibration.py',HERE/'phase_events.json',HERE/'engagement.json',
             HERE/'cross_spectra.json',HERE/'observations.json',parent/'receipt.json',model.previous/'receipt.json',
             model.generated/'receipt.json']
    signature = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = dest/'receipt.json'
    if ready.exists():
        m = json.loads(ready.read_text(encoding='utf8'))
        assert m['signature']==signature and all(digest(dest/k)==v for k,v in m['outputs'].items())
        if not verify:
            return
    assert digest(HERE/'phase_events.npz')==json.loads((HERE/'phase_events.json').read_text(encoding='utf8'))['output']
    data=features()
    with np.load(HERE/'phase_events.npz') as events:
        views={'event':events['force'],'entry':data['entry_force'],'response':data['response_force']}
    records={'central':[],'extended':[]}
    for domain in sorted(table.tool.unique()):
        donor = table[table.tool==domain]
        valid = table[table.tool!=domain].set_index('signal_row')
        f = model.fold(donor,valid.index.to_numpy())
        p = model.score(donor,f)[0]
        prior = fractions(p)
        truth = fractions(valid.loc[f.ids,'stage_code'].to_numpy())[1]
        obs = {k:cal.proposals(v,donor,f.ids,f.ref) for k,v in views.items()}
        all_responses = {v+'|'+k:q for v,est in obs.items() for k,q in est.items()}
        for name,late in [('central',obs['event']),('extended',all_responses)]:
            first,last = scenarios(prior,obs['event'],late)
            inputs = {'event':views['event']} if name=='central' else views
            bank = stage_duration.proposals(inputs,donor,f,first,prior,last)
            records[name].append((truth,first,last,bank))
    rules, report = {},{}
    for name, cases in records.items():
        measured = ('event',) if name=='central' else ('event','entry','response')
        groups={'geometry':('geometry','guard'),'signal':measured,'combined':('geometry','guard',*measured)}
        for mode,keys in groups.items():
            choices,detail=stage_duration.choose(cases,keys)
            for policy,rule in choices.items():
                rules[name,mode,policy]=rule
            report[name+'/'+mode]=detail
    lock=dict(source_tools=sorted(map(int,table.tool.unique())),source_rows=table.signal_row.to_list(),
              signature=signature,source_duration_validation=report)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((dest/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(dest,'lock.json',lock)
    f=model.fold(table,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    into=np.argsort(restore)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    out=dict(test=model.test,h=f.ref['ht'][restore])
    learned={}
    traces={}
    with np.load(parent/'predictions.npz') as previous:
        for seed in ('real',*SEEDS):
            p,_,_=model.score(table,f,seed)
            out[f'baseline_{seed}']=p[restore]
            np.testing.assert_array_equal(p[restore],previous[f'baseline_{seed}'])
            first_stage=previous[f'event_force_resolution_{seed}'][into]
            early=fractions(first_stage)[0]
            prior=fractions(p)
            for name,base_name in [('central','event_force_resolution'),('extended','entry_plus_force_resolution')]:
                last=fractions(previous[f'{base_name}_{seed}'])[1]
                key=(name,early,last,*prior)
                if key not in learned:
                    inputs={'event':views['event']} if name=='central' else views
                    learned[key]=stage_duration.proposals(inputs,table,f,np.array([early]),prior,last)
                bank=learned[key]
                aligned=assign(f,first_stage,last)
                out[f'{name}_fixed_early_{seed}']=aligned[restore]
                if name=='central':
                    np.testing.assert_array_equal(aligned,first_stage)
                for (arm,mode,policy),rule in rules.items():
                    if name!=arm:
                        continue
                    prop=sum(w*(last+s*(bank[k][0]-last)) for (k,s),w in rule)
                    new=assign(f,first_stage,prop)
                    out[f'{name}_{mode}_{policy}_{seed}']=new[restore]
                if seed=='real':
                    traces[name]=dict(first=early,original_late=last,conditional={k:float(v[0]) for k,v in bank.items()})
    if verify:
        with np.load(dest/'predictions.npz') as m:
            assert set(m.files)==set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(v,m[k])
        return
    export(dest,'curves.json',dict(conditional_estimates=traces,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(dest/'predictions.npz',**out)
    export(dest,'receipt.json',dict(signature=signature,outputs={k:digest(dest/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed landmark-conditional middle duration',held,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    arg=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
