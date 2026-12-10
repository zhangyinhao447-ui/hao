"""Calibrate each transition against real source blades, allowing a new cutter to extrapolate."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import landmark_extrapolation as ext
from ordinal import reference, sensor_summary
from run_absolute import load
from run_curve import CACHE, HERE, SEEDS, arrays, ce, exp, prior, split
from run_profiles import apply
from shape_bridge import derived


def run(held):
    root = HERE / 'extrapolation' / f'C{held}'
    parent = HERE / 'increments' / f'C{held}'
    generated = HERE / 'paired' / f'C{held}'
    root.mkdir(parents=True, exist_ok=True)
    for folder in (parent, generated):
        assert all(prior.sha(folder/name) == digest for name, digest in load(folder/'receipt.json')['outputs'].items())
    inputs = [Path(__file__), Path(ext.__file__), parent/'receipt.json', generated/'receipt.json']
    signature = {str(f.relative_to(HERE.parent)): prior.sha(f) for f in inputs}
    if (root/'receipt.json').exists():
        rec = load(root/'receipt.json')
        assert rec['signature'] == signature and all(prior.sha(root/k) == v for k,v in rec['outputs'].items())
        return
    tr, te, src, _, domain, *_ = split(held)
    fc = ['flute_1','flute_2','flute_3']
    src[fc] = pd.read_csv(CACHE/'cuts.csv', usecols=fc).iloc[tr].to_numpy()
    means, _, _ = arrays()
    orders = np.load(ce.OLD/'features/orders.npy', mmap_mode='r')[:, :3]
    observed = sensor_summary(means, orders)
    waves = np.load(HERE/'features/pulses.npy', mmap_mode='r')
    route = load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']

    def estimate(table, rows, outer=False):
        sr = table.signal_row.to_numpy()
        aux = observed if outer and route == 'boundary_calibrated' else orders[:,:,-1,-1]
        ids = rows[exp.old.anonymous_order(means[rows], aux[rows])]
        ref = reference(observed[sr], observed[ids], table.tool.to_numpy(), table.stage_code.to_numpy(), table.wear.to_numpy())
        if outer and route == 'boundary_calibrated':
            ref = derived(observed[sr], observed[ids], table, ref)
        donors = []
        for group in ref['source_rows']:
            known = table.iloc[group]
            desc, knots = ext.donor(waves[sr[group]], ref['hs'][group], known[fc].to_numpy(), known.run.to_numpy())
            np.testing.assert_allclose(knots[-1], [(known.stage_code < s).sum() for s in (1,2)], atol=.01)
            donors.append((desc,knots))
        target, _ = ext.track(waves[ids],ref['ht'])
        candidates = ext.estimates(donors,ext.landmarks(target.mean(axis=1)))
        return ids, ref['ht'], candidates

    cv = []
    for tool in np.unique(domain):
        donor = src[src.tool == tool]; valid = src[src.tool != tool]
        ids, h, proposed = estimate(donor, valid.signal_row.to_numpy())
        stages = valid.set_index('signal_row').loc[ids,'stage_code'].to_numpy()
        cv.append((proposed, np.array([(stages < k).sum() for k in (1,2)])))
    keys = list(cv[0][0]); error = np.stack([[opt[k]-truth for k in keys] for opt,truth in cv])
    risk = (np.mean(abs(error),axis=0) + np.max(abs(error),axis=0))/2
    which = np.argmin(risk,axis=0); col = np.arange(2)
    methods = [keys[i] for i in which]; radius = np.median(abs(error[:,which,col]),axis=0)
    prior.dump(root/'lock.json',dict(sources=np.unique(domain).tolist(), selected=methods,
        radius=radius.tolist(), source_errors=error.tolist(), candidates=keys, signature=signature))
    ids,h,proposed = estimate(src,np.random.default_rng(73051).permutation(te),True)
    predicted = np.array([proposed[k][j] for j,k in enumerate(methods)])
    restore = np.argsort(ids); h=h[restore]; out=dict(test=te,h=h); updates={}
    with np.load(parent/'pred.npz') as base:
        np.testing.assert_allclose(h,base['h'],rtol=0,atol=1e-8)
        for seed in ('real',*SEEDS):
            p=base[f'full_{seed}']; pred,b=apply(h,p,predicted,radius); direct,_=apply(h,p,predicted,np.zeros(2))
            out[f'full_{seed}']=pred; out[f'svm_{seed}']=p; out[f'proposal_{seed}']=direct
            updates[str(seed)] = int(np.count_nonzero(pred!=p))
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(h,b)
    prior.dump(root/'trace.json',dict(target_boundary_estimate=predicted.tolist(),changed=updates,
        generated_inputs={str(s):prior.sha(generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=signature,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))
    print('Source-calibrated blade timing', held, methods, 'radius',radius.round(1), 'proposal',predicted.round(1), 'changed',updates,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('held',type=int,choices=prior.TOOLS)
    with threadpool_limits(limits=1):run(parser.parse_args().held)
