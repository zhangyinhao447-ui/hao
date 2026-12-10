"""Learn an early and a late localization rule separately, using measured donors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import damage
import overlapping_curves as overlap
import signed_bends
from incumbent import HERE,SEEDS,Incumbent,decode
from observations import digest
from run_paths import features
from run_travel import export


GROUPS = {'center':('central','central_phase'),'central_phase':('central_phase',),
          'entry':('entry_force','response_force'),'force':('central','travel','central_phase','entry_force','response_force'),
          'supplemental':('response_vibration_ae',)}
NUMBERS = (.6,2.,8.,32.)


def estimates(views, table, fold):
    windows, signed, trace = {},{},{}
    for key,x in views.items():
        windows[key] = overlap.estimate(x,table,fold.ids,fold.ref)
        signed[key],trace[key] = signed_bends.surfaces(x,table,fold.ids,fold.ref)
    return windows,signed,trace


def evidence(group,bank,sign,risks,knots):
    candidates = {v+'/'+k:z for v in group for k,z in bank[v].items()}
    reference = {v+'/'+k:z for v in group for k,z in risks[v].items()}
    points = overlap.calibrated(candidates,reference)
    for method in ('full','interior','reconciled'):
        sub = {k:v for k,v in candidates.items() if k.endswith('/'+method)}
        result = overlap.calibrated(sub,reference)
        points[method] = result['source_and_repeat']
    fractions = knots/315.
    surfaces = {}
    for tag,p in points.items():
        delta = (fractions-p)/.085
        surfaces[tag] = -(np.sqrt(1.+delta*delta)-1.)
    signed_keys = list(sign[group[0]])
    for key in signed_keys:
        combined = np.median([sign[v][key] for v in group],axis=0)
        profiles = []
        for j in range(2):
            positions,back = np.unique(knots[:,j],return_inverse=True)
            marginal = np.full(len(positions),-np.inf)
            np.maximum.at(marginal,back,combined)
            profiles.append(damage.stable(marginal)[back])
        surfaces[key] = np.column_stack(profiles)
    return surfaces,{k:v.tolist() for k,v in points.items()}


def choose(rows,keys):
    options = [('original',0.)]+[(k,w) for w in NUMBERS for k in keys]
    choices = []
    cv = []
    for j in range(2):
        accuracies = []
        for f,p,base,truth,s in rows:
            scores = []
            for k,w in options:
                pred = p if not w else decode(f.ref['ht'],f.knots,base+w*s[k][:,j])[0]
                scores.append(100*np.mean((pred<=j)==(truth<=j)))
            accuracies.append(scores)
        a = np.asarray(accuracies)
        value = .5*(a.mean(0)+a.min(0))
        eligible = np.flatnonzero((a-a[:,[0]]).min(0)>=-1.)
        selected = int(eligible[np.argmax(value[eligible])])
        active = 1+int(np.argmax(value[1:]))
        choices.append((options[selected],options[active]))
        cv.append(dict(selected=selected,nonzero=active,accuracy=accuracies))
    return choices,dict(options=options,source_accuracy=cv)


def decision(f,p,score,s,selection):
    if all(w == 0 for k,w in selection):
        return p
    z = score.copy()
    for j,(k,w) in enumerate(selection):
        if w:
            z += w*s[k][:,j]
    return decode(f.ref['ht'],f.knots,z)[0]


def run(held,scramble=62051,verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'localization'/f'C{held}'
    path.mkdir(exist_ok=True,parents=True)
    files = [Path(__file__),HERE/'overlapping_curves.py',HERE/'history_calibration.py',HERE/'signed_bends.py',
             HERE/'incumbent.py',HERE/'damage.py',HERE/'engagement.py',HERE/'engagement.json',HERE/'observations.json',
             HERE/'cross_spectra.json',HERE/'run_paths.py',model.previous/'receipt.json',model.generated/'receipt.json']
    sig = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = path/'receipt.json'
    if ready.exists():
        r = json.loads(ready.read_text(encoding='utf8'))
        assert r['signature']==sig and all(digest(path/k)==v for k,v in r['outputs'].items())
        if not verify:
            return
    views = features()
    inner = []
    for tool in sorted(src.tool.unique()):
        train = src[src.tool==tool]
        valid = src[src.tool!=tool].set_index('signal_row')
        f = model.fold(train,valid.index.to_numpy())
        p,_,b = model.score(train,f)
        w,s,_ = estimates(views,train,f)
        actual = valid.loc[f.ids,'stage_code'].to_numpy()
        optical = valid.loc[f.ids,'wear'].to_numpy()[np.argsort(f.ref['ht'],kind='stable')]
        bounds = np.mean(actual[:,None]<np.array([1,2])[None,:],axis=0)
        errors = {v:overlap.source_errors(data,optical,bounds) for v,data in w.items()}
        inner.append((f,p,b,actual,w,s,errors))
    source_risk = {}
    for v in views:
        source_risk[v] = {k:np.maximum(inner[0][-1][v][k],inner[1][-1][v][k]) for k in inner[0][-1][v]}
    choices,validation = {},{}
    for name,g in GROUPS.items():
        rows = []
        for i,(f,p,b,y,w,s,_) in enumerate(inner):
            surf,_ = evidence(g,w,s,inner[1-i][-1],f.knots)
            rows.append((f,p,b,y,surf))
        types = {'crop':[k for k in surf if '/' not in k],
                 'bends':[k for k in surf if '/' in k], 'joint':list(surf)}
        for mode,keys in types.items():
            tag = name+'_'+mode
            choices[tag],validation[tag] = choose(rows,keys)
    lock = dict(source_rows=src.signal_row.to_list(),source_tools=sorted(map(int,src.tool.unique())),
                signature=sig,selection=validation,decisions=choices)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    f = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    w,s,mech = estimates(views,src,f)
    surfaces,trace = {},{}
    for name,g in GROUPS.items():
        surfaces[name],trace[name] = evidence(g,w,s,source_risk,f.knots)
    pred = dict(test=model.test,h=f.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as old:
        for seed in ('real',*SEEDS):
            p,_,score = model.score(src,f,seed)
            np.testing.assert_array_equal(p[restore],old[f'full_{seed}'])
            pred[f'baseline_{seed}'] = p[restore]
            for tag,options in choices.items():
                name,_ = tag.rsplit('_',1)
                for idx,arm in enumerate(('full','nonzero')):
                    pred[f'{tag}_{arm}_{seed}'] = decision(f,p,score,surfaces[name],[o[idx] for o in options])[restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(pred)==set(check.files)
            for k,v in pred.items():
                np.testing.assert_array_equal(v,check[k])
        return
    export(path,'curves.json',dict(estimated_boundaries=trace,signed_bends=mech,
                                   generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**pred)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed independent phase decisions',held,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
