"""Calibrate the two existing decision boundaries against uneven donor sampling."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import resolution_calibration as calibration
import source_thinning as thinning
from incumbent import HERE, SEEDS, Incumbent
from observations import digest
from run_paths import features
from run_travel import export


GROUPS = {'central': ('central_phase',), 'entry': ('entry_force', 'response_force')}
POLICIES = ('thirds', 'stages')


def source_set(data, h, policy):
    order = np.argsort(data.run.to_numpy(), kind='stable')
    y = data.stage_code.to_numpy()[order]
    masks = thinning.profiles(y, policy)
    outcome = thinning.measured_targets(data.wear.to_numpy()[order], masks)
    np.testing.assert_allclose(outcome[0, :2], (y[:, None] < np.array([1, 2])).mean(0), rtol=0., atol=1.e-10)
    return data.signal_row.to_numpy()[order], h[order], masks, outcome


def estimates(views, source, target):
    ids, h, masks = target
    values = {}
    for name, x in views.items():
        donors = [thinning.describe(x[idx], sample, progress) for idx, progress, sample, _ in source]
        dest = thinning.describe(x[ids], masks, h)
        bank = thinning.predict(donors, dest, [w for _, _, _, w in source])
        values.update({name + '|' + k: v for k, v in bank.items()})
    return values


def run(held, scramble=35091, verify=False):
    model = Incumbent(held)
    table = model.src
    path = HERE / 'thinning' / f'C{held}'
    path.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), HERE / 'source_thinning.py', HERE / 'incumbent.py', HERE / 'engagement.json',
             HERE / 'observations.json', HERE / 'cross_spectra.json', HERE / 'run_paths.py',
             HERE / 'history_calibration.py', HERE / 'resolution_calibration.py',
             model.previous / 'receipt.json', model.generated / 'receipt.json']
    signature = {str(f.relative_to(HERE.parent)): digest(f) for f in files}
    ready = path / 'receipt.json'
    if ready.exists():
        meta = json.loads(ready.read_text(encoding='utf8'))
        assert meta['signature'] == signature and all(digest(path / k) == v for k, v in meta['outputs'].items())
        if not verify:
            return
    x = features()
    views = {k: x[k] for names in GROUPS.values() for k in names}
    cv = {p: [] for p in POLICIES}
    ranges = {p: {} for p in POLICIES}
    for i in sorted(table.tool.unique()):
        donor = table[table.tool == i]
        valid = table[table.tool != i]
        f = model.fold(donor, valid.signal_row.to_numpy())
        prior = model.score(donor, f)[0]
        g = valid.set_index('signal_row', drop=False).loc[f.ids]
        loc = {int(j): u for u, j in enumerate(f.ids)}
        for policy in POLICIES:
            dataset = source_set(donor, f.ref['hs'], policy)
            target_ids, h, subsets, expected = source_set(g, f.ref['ht'], policy)
            preds = estimates(views, [dataset], (target_ids, h, subsets))
            prior_by_run = prior[[loc[int(j)] for j in target_ids]]
            cv[policy].append(thinning.risk(preds, subsets, expected[:, :2], prior_by_run))
            ranges[policy][int(i)] = dict(count=len(dataset[2]), min_records=min(map(len, dataset[2])),
                early_bounds=[float(dataset[3][:, 0].min()), float(dataset[3][:, 0].max())],
                late_bounds=[float(dataset[3][:, 1].min()), float(dataset[3][:, 1].max())])
    rules, details = {}, {}
    for policy in POLICIES:
        for name, names in GROUPS.items():
            selected, report = calibration.learn(cv[policy], names, 4 / 315)
            for mode in ('resolution', 'risk_average'):
                label = f'{policy}_{name}_{mode}'
                rules[label], details[label] = selected[mode], report[mode]
    lock = dict(source_tools=sorted(map(int, table.tool.unique())), source_rows=table.signal_row.to_list(),
                signature=signature, validation=details, observed_subsets=ranges)
    if verify:
        assert json.dumps(lock, sort_keys=True) == json.dumps(json.loads((path / 'lock.json').read_text(encoding='utf8')), sort_keys=True)
    else:
        export(path, 'lock.json', lock)
    f = model.fold(table, np.random.default_rng(scramble).permutation(model.test), outer=True)
    restore = np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore], model.test)
    out = dict(test=model.test, h=f.ref['ht'][restore])
    predictions = {}
    ids = table.tool.to_numpy()
    for policy in POLICIES:
        donors = [source_set(table[ids == i], f.ref['hs'][ids == i], policy) for i in sorted(table.tool.unique())]
        predictions[policy] = estimates(views, donors, (f.ids, f.ref['ht'], [np.arange(len(f.ids))]))
    with np.load(model.previous / 'pred.npz') as old:
        for seed in ('real', *SEEDS):
            p, _, margin = model.score(table, f, seed)
            np.testing.assert_array_equal(p[restore], old[f'full_{seed}'])
            out[f'baseline_{seed}'] = p[restore]
            for name, rule in rules.items():
                data = predictions[name.split('_')[0]]
                out[f'{name}_{seed}'] = calibration.classify(f, p, margin, data, rule)[restore]
    if verify:
        with np.load(path / 'predictions.npz') as stored:
            assert set(stored.files) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(v, stored[k])
        return
    export(path, 'curves.json', dict(actual_subset_predictions={p: {k: v[0].tolist() for k, v in z.items()} for p, z in predictions.items()},
        generated={str(s): digest(model.generated / f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path / 'predictions.npz', **out)
    export(path, 'receipt.json', dict(signature=signature, outputs={k: digest(path / k) for k in ('lock.json', 'curves.json', 'predictions.npz')}))
    print('Sealed measured donor subsets', held, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held', type=int, choices=(1, 4, 6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
