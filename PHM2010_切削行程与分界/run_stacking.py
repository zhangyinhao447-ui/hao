"""Reconstruct relative optical wear by calibrating independent single-donor predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

import curve_stack as stack
import damage
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_travel import export


GROUPS = {'center': ('central', 'force_spectrum'),
          'travel': ('central', 'force_spectrum', 'contrast', 'travel'),
          'multisensor': ('central', 'force_spectrum', 'contrast', 'travel', 'coupled', 'vibration')}
OPTIONS = [(0, 'both', 0.)] + [
    (idx, evidence, weight) for weight in (.5, 2., 8., 16.)
    for evidence in ('shape', 'threshold', 'both') for idx in range(len(stack.SETTINGS))]


def load_features():
    for file, receipt in [('observations.npy', 'observations.json'), ('cross_spectra.npz', 'cross_spectra.json')]:
        assert digest(HERE/file) == json.loads((HERE/receipt).read_text(encoding='utf8'))['output']
    obs = np.load(HERE/'observations.npy', mmap_mode='r')
    with np.load(HERE/'cross_spectra.npz') as z:
        features = {'force_spectrum': z['original_force'], 'coupled': z['original_coupled']}
    for name in ('central', 'contrast', 'travel'):
        features[name] = damage.views(obs, name)
    features['vibration'] = damage.views(obs, 'travel', 'extra')
    return features


def candidates(features, source, fold, ordered_ids, health):
    restore = pd.Index(fold.ids).get_indexer(ordered_ids)
    assert len(np.unique(restore)) == len(restore) and min(restore) >= 0
    bank = {name: stack.projected(stack.library(x, source, fold.ids, fold.ref)[restore], health)
            for name, x in features.items()}
    return {group: np.column_stack([bank[k] for k in keys]) for group, keys in GROUPS.items()}


def classify(fold, original, scores, surfaces, option):
    idx, evidence, weight = option
    if weight == 0:
        return original
    return decode(fold.ref['ht'], fold.knots, scores + weight*surfaces[idx][evidence])[0]


def run(held, scramble=50761, verify=False):
    model = Incumbent(held)
    src = model.src
    target_dir = HERE/'stacking'/f'C{held}'
    target_dir.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), HERE/'curve_stack.py', HERE/'damage.py', HERE/'incumbent.py',
             HERE/'observations.json', HERE/'cross_spectra.json', model.previous/'receipt.json',
             model.generated/'receipt.json']
    signature = {str(f.relative_to(HERE.parent)): digest(f) for f in files}
    receipt = target_dir/'receipt.json'
    if receipt.exists():
        r = json.loads(receipt.read_text(encoding='utf8'))
        assert r['signature'] == signature and all(digest(target_dir/k) == v for k,v in r['outputs'].items())
        if not verify:
            return
    features = load_features()
    donors = [g for _, g in src.groupby('tool', sort=True)]
    labels, true_curves, thresholds, source_views, source_folds = [], [], [], [], []
    for donor in donors:
        other = src[src.tool != donor.tool.iloc[0]].set_index('signal_row')
        fold = model.fold(donor, other.index.to_numpy())
        y = other.loc[fold.ids, 'stage_code'].to_numpy()
        measured = other.loc[fold.ids, 'wear'].to_numpy()
        relative = (measured-measured.min())/(measured.max()-measured.min())
        true_curves.append(gaussian_filter1d(relative[np.argsort(fold.ref['ht'], kind='stable')], 2., mode='nearest'))
        thresholds.append(np.array([relative[y >= j].min() for j in (1, 2)]))
        p, _, base = model.score(donor, fold)
        labels.append(y)
        source_folds.append((fold, p, base))
        source_views.append(candidates(features, donor, fold, fold.ids, fold.ref['ht']))

    choices, log, params = {}, {}, {}
    for name in GROUPS:
        series = [v[name] for v in source_views]
        cv, risk = stack.cross_validation(series, true_curves)
        metrics = []
        for i, (fold, p, base) in enumerate(source_folds):
            surfaces = [stack.evidence(cv[i][s], thresholds[1-i]) for s in stack.SETTINGS]
            metrics.append([100*np.mean(classify(fold, p, base, surfaces, o) == labels[i]) for o in OPTIONS])
        cv_acc = np.array(metrics)
        utility = (cv_acc.mean(axis=0) + cv_acc.min(axis=0))/2
        eligible = np.flatnonzero((cv_acc-cv_acc[:, [0]]).min(axis=0) >= -1.)
        main = int(eligible[np.argmax(utility[eligible])])
        active = 1 + int(np.argmax(utility[1:]))
        choices[name] = (main, active)
        log[name] = dict(selected=main, nonzero=active, cv_accuracy=metrics,
                         optical_rmse_by_setting=[risk[s] for s in stack.SETTINGS])
        params[name] = {i: stack.fit(series, true_curves, np.ones(len(labels[0]), bool), *s)
                        for i,s in enumerate(stack.SETTINGS)}
    lock = dict(source_tools=sorted(map(int, src.tool.unique())), source_rows=src.signal_row.to_list(),
                signature=signature, options=OPTIONS, regression_settings=stack.SETTINGS, selection=log)
    if verify:
        assert json.dumps(lock, sort_keys=True) == json.dumps(json.loads((target_dir/'lock.json').read_text(encoding='utf8')), sort_keys=True)
    else:
        export(target_dir, 'lock.json', lock)

    outer = model.fold(src, np.random.default_rng(scramble).permutation(model.test), outer=True)
    restore = np.argsort(outer.ids)
    np.testing.assert_array_equal(outer.ids[restore], model.test)
    tables = [candidates(features, donor, model.fold(donor, outer.ids), outer.ids, outer.ref['ht']) for donor in donors]
    surfaces, curves = {}, {}
    for name in GROUPS:
        library = np.mean([v[name] for v in tables], axis=0)
        curves[name] = [stack.predict(params[name][k], library) for k in range(len(stack.SETTINGS))]
        surfaces[name] = [stack.evidence(z, np.mean(thresholds, axis=0)) for z in curves[name]]
    pred = dict(test=model.test, h=outer.ref['ht'][restore])
    with np.load(model.previous/'pred.npz') as archive:
        for seed in ('real', *SEEDS):
            p, _, score = model.score(src, outer, seed)
            np.testing.assert_array_equal(p[restore], archive[f'full_{seed}'])
            pred[f'baseline_{seed}'] = p[restore]
            for name in GROUPS:
                for variant, idx in zip(('full', 'nonzero'), choices[name]):
                    pred[f'{name}_{variant}_{seed}'] = classify(outer, p, score, surfaces[name], OPTIONS[idx])[restore]
    if verify:
        with np.load(target_dir/'predictions.npz') as stored:
            assert set(stored.files) == set(pred)
            for k,v in pred.items():
                np.testing.assert_array_equal(v, stored[k])
        return
    export(target_dir, 'curves.json', dict(
        relative_wear_by_setting={k:[c.tolist() for c in v] for k,v in curves.items()},
        generated={str(seed):digest(model.generated/f'features_{seed}.npz') for seed in SEEDS}))
    np.savez_compressed(target_dir/'predictions.npz', **pred)
    export(target_dir, 'receipt.json', dict(signature=signature, outputs={
        name:digest(target_dir/name) for name in ('lock.json', 'curves.json', 'predictions.npz')}))
    print('Sealed cross-predicted optical stack', held, choices, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('held', type=int, choices=(1, 4, 6))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
