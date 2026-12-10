"""Register measured donor and target trajectories before assigning wear boundaries."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import damage
import engagement
import path_alignment
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_travel import export


CURVES = ['/'.join(v) for v in itertools.product(('level','shape'), ('sharp','soft'), ('stage','bend','both'))]
OPTIONS = [('baseline', 0.)] + [(name, weight) for weight in (.5,2.,8.,24.) for name in CURVES]


def features():
    for data, manifest in [('engagement.npz','engagement.json'), ('observations.npy','observations.json'),
                           ('cross_spectra.npz','cross_spectra.json')]:
        assert digest(HERE/data) == json.loads((HERE/manifest).read_text(encoding='utf8'))['output']
    obs = np.load(HERE/'observations.npy', mmap_mode='r')
    with np.load(HERE/'engagement.npz') as f:
        z = f['responses']
    out = {name:damage.views(obs, name) for name in ('central','travel')}
    with np.load(HERE/'cross_spectra.npz') as f:
        out['central_phase'] = f['original_force']
    for name, modality, response in [('entry_force','force','levels'),('response_force','force','difference'),
                                     ('response_vibration_ae','extra','difference')]:
        out[name] = engagement.views(z, modality, response)
    return out


def decide(fold, base, score, evidence, option):
    criterion, gain = option
    return base if gain == 0 else decode(fold.ref['ht'], fold.knots, score+gain*evidence[criterion])[0]


def run(held, scramble=29110, verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE/'paths'/f'C{held}'
    path.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), HERE/'path_alignment.py',HERE/'incumbent.py',HERE/'damage.py',HERE/'engagement.py',
             HERE/'engagement.json',HERE/'observations.json',HERE/'cross_spectra.json',model.previous/'receipt.json',
             model.generated/'receipt.json']
    sig = {str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready = path/'receipt.json'
    if ready.exists():
        old = json.loads(ready.read_text(encoding='utf8'))
        assert old['signature'] == sig and all(digest(path/k) == v for k,v in old['outputs'].items())
        if not verify:
            return
    views = features()
    names = list(views) + ['center_consensus','engagement_consensus']
    source_scores = {name:[] for name in names}
    def estimate(donor, fold):
        estimates, curves = {}, {}
        for name, data in views.items():
            estimates[name], curves[name] = path_alignment.estimate(data, donor, fold.ids, fold.ref)
        for name, keys in [('center_consensus', ('central','central_phase')),
                           ('engagement_consensus',('central','entry_force','response_force'))]:
            estimates[name] = {c:np.median([estimates[k][c] for k in keys],axis=0) for c in CURVES}
        return estimates, curves

    for tool in sorted(src.tool.unique()):
        train = src[src.tool==tool]
        val = src[src.tool!=tool].set_index('signal_row')
        fold = model.fold(train, val.index.to_numpy())
        p, _, b = model.score(train,fold)
        truth = val.loc[fold.ids, 'stage_code'].to_numpy()
        estimates, _ = estimate(train, fold)
        for name in names:
            source_scores[name].append([100*np.mean(decide(fold,p,b,estimates[name],o)==truth) for o in OPTIONS])
    choices, validation = {}, {}
    for name, data in source_scores.items():
        matrix = np.array(data)
        utility = .5*(matrix.mean(0)+matrix.min(0))
        eligible = np.flatnonzero((matrix-matrix[:,[0]]).min(0) >= -1.)
        main = int(eligible[np.argmax(utility[eligible])])
        active = 1+int(np.argmax(utility[1:]))
        choices[name] = (main,active)
        validation[name] = dict(selected=main, nonzero=active, source_accuracy=data)
    lock = dict(source_rows=src.signal_row.to_list(), source_tools=sorted(map(int,src.tool.unique())),
                options=OPTIONS, signature=sig, selection=validation)
    if verify:
        assert json.dumps(lock,sort_keys=True) == json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    fold = model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore = np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore],model.test)
    estimates, traces = estimate(src,fold)
    out = dict(test=model.test,h=fold.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as prev:
        for s in ('real',*SEEDS):
            p, _, b = model.score(src,fold,s)
            np.testing.assert_array_equal(p[restore],prev[f'full_{s}'])
            out[f'baseline_{s}'] = p[restore]
            for name in names:
                for arm, idx in zip(('full','nonzero'),choices[name]):
                    out[f'{name}_{arm}_{s}'] = decide(fold,p,b,estimates[name],OPTIONS[idx])[restore]
    if verify:
        with np.load(path/'predictions.npz') as check:
            assert set(check.files) == set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(check[k],v)
        return
    export(path,'curves.json',dict(calibration=traces, generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=sig,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed cross-tool paths',held,choices,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
