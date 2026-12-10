"""Test whether load-phase events add out-of-cutter information on wear boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import resolution_calibration as cal
from incumbent import HERE, SEEDS, Incumbent
from observations import digest
from run_paths import features
from run_travel import export


GROUPS = {
    'event_force': ('event_force',),
    'central_force': ('central_phase', 'event_force'),
    'central_acoustic': ('event_force', 'event_acoustic', 'central_phase'),
    'entry_control': ('entry_force', 'response_force'),
    'entry_plus_force': ('entry_force', 'response_force', 'event_force'),
    'entry_plus_acoustic': ('entry_force', 'response_force', 'event_force', 'event_acoustic')
}


def run(held, scramble=94267, verify=False):
    model = Incumbent(held)
    src = model.src
    path = HERE / 'events' / f'C{held}'
    path.mkdir(exist_ok=True, parents=True)
    parent = HERE / 'resolution' / f'C{held}'
    files = [Path(__file__), HERE / 'phase_events.json', HERE / 'phase_events.py', HERE / 'run_paths.py',
             HERE / 'engagement.json', HERE / 'observations.json', HERE / 'cross_spectra.json',
             HERE / 'resolution_calibration.py', HERE / 'history_calibration.py', HERE / 'incumbent.py',
             parent / 'receipt.json', model.previous / 'receipt.json', model.generated / 'receipt.json']
    signature = {str(p.relative_to(HERE.parent)): digest(p) for p in files}
    ready = path / 'receipt.json'
    if ready.exists():
        meta = json.loads(ready.read_text(encoding='utf8'))
        assert meta['signature'] == signature and all(digest(path / k) == v for k, v in meta['outputs'].items())
        if not verify:
            return
    assert digest(HERE / 'phase_events.npz') == json.loads((HERE / 'phase_events.json').read_text(encoding='utf8'))['output']
    original = features()
    views = {k: original[k] for k in ('entry_force', 'response_force', 'central_phase')}
    with np.load(HERE / 'phase_events.npz') as stored:
        views.update({'event_' + k: stored[k] for k in stored.files})
    def estimate(table, f):
        return {v + '|' + k: z for v, data in views.items() for k, z in cal.proposals(data, table, f.ids, f.ref).items()}
    records = []
    for d in sorted(src.tool.unique()):
        train = src[src.tool == d]
        valid = src[src.tool != d].set_index('signal_row')
        fold = model.fold(train, valid.index.to_numpy())
        pred = model.score(train, fold)[0]
        records.append(cal.risk_table(pred, fold.ref, valid.loc[fold.ids], estimate(train, fold)))
    selected, details = {}, {}
    for group, keys in GROUPS.items():
        rule, report = cal.learn(records, keys, 4 / 315)
        for mode in ('resolution', 'risk_average'):
            name = group + '_' + mode
            selected[name], details[name] = rule[mode], report[mode]
    lock = dict(source_tools=sorted(map(int, src.tool.unique())), source_rows=src.signal_row.to_list(),
                signature=signature, source_risks=details)
    if verify:
        assert json.dumps(lock, sort_keys=True) == json.dumps(json.loads((path / 'lock.json').read_text(encoding='utf8')), sort_keys=True)
    else:
        export(path, 'lock.json', lock)
    fold = model.fold(src, np.random.default_rng(scramble).permutation(model.test), outer=True)
    restore = np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore], model.test)
    bank = estimate(src, fold)
    out = dict(test=model.test, h=fold.ref['ht'][restore])
    with np.load(parent / 'predictions.npz') as old:
        for seed in ('real', *SEEDS):
            p, _, margin = model.score(src, fold, seed)
            out[f'baseline_{seed}'] = p[restore]
            np.testing.assert_array_equal(p[restore], old[f'baseline_{seed}'])
            for name, rule in selected.items():
                result = cal.classify(fold, p, margin, bank, rule)[restore]
                out[f'{name}_{seed}'] = result
                if name.startswith('entry_control_'):
                    counterpart = name.replace('entry_control_', 'entry_')
                    np.testing.assert_array_equal(result, old[f'{counterpart}_{seed}'])
    if verify:
        with np.load(path / 'predictions.npz') as saved:
            assert set(saved.files) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(v, saved[k])
        return
    export(path, 'curves.json', dict(phase_event_estimates={k:v[0].tolist() for k,v in bank.items()},
        generated={str(s): digest(model.generated / f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path / 'predictions.npz', **out)
    export(path, 'receipt.json', dict(signature=signature, outputs={k: digest(path / k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed load phase events', held, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held', type=int, choices=(1, 4, 6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
