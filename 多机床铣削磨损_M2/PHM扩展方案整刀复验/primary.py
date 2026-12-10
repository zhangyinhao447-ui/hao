"""Single implementation of the accepted PHM event, duration and ordering readout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PHM = ROOT.parent.parent / 'PHM2010_切削行程与分界'
sys.path.insert(0, str(PHM))
import incumbent
import engagement
import local_order
import resolution_calibration as cal
import stage_duration
from observations import PREPARED, digest
from run_confirmation import fixed_counts, group_scores
from run_duration import assign, fractions, scenarios
from run_ordering import scores


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2, default=lambda x: x.tolist()), encoding='utf8')


def observe(views, train, fold):
    estimates = {k: cal.proposals(v, train, fold.ids, fold.ref) for k, v in views.items()}
    merged = {name+'|'+k: v for name, group in estimates.items() for k,v in group.items()}
    return estimates['event_force'], merged


def fit_rules(model, views, groups):
    event_rows, duration_rows, order_rows = [], [], []
    phase = views['event_force'].mean(1)
    for tool in sorted(model.src.tool.unique()):
        donor = model.src[model.src.tool == tool]
        other = model.src[model.src.tool != tool].set_index('signal_row')
        fold = model.fold(donor, other.index.to_numpy())
        valid = other.loc[fold.ids]
        baseline = model.score(donor, fold)[0]
        early, merged = observe(views, donor, fold)
        event_rows.append(cal.risk_table(baseline, fold.ref, valid, merged))
        prior = fractions(baseline)
        first, last = scenarios(prior, early, merged)
        # Only the geometry and guard family participates in the published primary.
        # These candidates use the optical source curves and the incoming landmarks.
        bank = stage_duration.proposals({}, donor, fold, first, prior, last)
        duration_rows.append((fractions(valid.stage_code.to_numpy())[1], first, last, bank))
        order_rows.append({k: local_order.ordering_loss(group_scores(v, groups[fold.ids]), valid.wear.to_numpy())
                           for k,v in scores(model, donor, fold, phase).items()})
    early_rule, early_report = cal.learn(event_rows, ('event_force',), 4/315)
    late_rule, late_report = cal.learn(event_rows, tuple(views), 4/315)
    duration, duration_report = stage_duration.choose(duration_rows, ('geometry','guard'))
    order, order_report = local_order.choose(order_rows)
    record = dict(early=early_report['resolution'], late=late_report['resolution'],
                  duration=duration['select'], local_order=order, duration_validation=duration_report,
                  local_order_validation=order_report)
    return (early_rule['resolution'], late_rule['resolution'], duration['select'], order), record


def readout(model, views, groups, rules, fold):
    early_rule, late_rule, duration, order_rule = rules
    table = model.src
    _, merged = observe(views, table, fold)
    selected = scores(model, table, fold, views['event_force'].mean(1))[order_rule]
    restore = np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore], model.test)
    out = dict(test=model.test)
    for seed in ('real', *incumbent.SEEDS):
        baseline, _, surface = model.score(table, fold, seed)
        first = cal.classify(fold, baseline, surface, merged, early_rule)
        extended = cal.classify(fold, baseline, surface, merged, late_rule)
        last = fractions(extended)[1]
        bank = stage_duration.proposals({}, table, fold, [fractions(first)[0]], fractions(baseline), last)
        new_cut = sum(w*(last+s*(bank[key][0]-last)) for (key,s),w in duration)
        population = assign(fold, first, new_cut)
        final, h = fixed_counts(population, selected, fold.ref['ht'], model.mu[fold.ids], groups[fold.ids])
        for key, val in [('baseline', baseline), ('event_force_resolution', first),
                         ('entry_plus_force_resolution', extended), ('extended_geometry_select', population),
                         ('confirmed_primary', final)]:
            out[f'{key}_{seed}'] = val[restore]
    out['h'] = h[restore]
    return out


def execute(dataset, held):
    dest = ROOT / ('reference' if dataset == 'phm' else 'expanded') / f'{dataset}_{held}'
    dest.mkdir(parents=True, exist_ok=True)
    if dataset == 'phm':
        model = incumbent.Incumbent(held)
        with np.load(PHM / 'engagement.npz') as e, np.load(PHM / 'phase_events.npz') as p:
            measured = e['responses']
            views = {'entry_force':engagement.views(measured,'force','levels'),
                     'response_force':engagement.views(measured,'force','difference'), 'event_force':p['force']}
        waves = np.load(PREPARED / 'waves.npy', mmap_mode='r')
        groups = np.array([hashlib.sha256(w.tobytes()).hexdigest() for w in waves])
    else:
        from m2_inputs import M2Model
        model = M2Model(held, dest)
        views, groups = model.views, model.groups
    rules, lock = fit_rules(model, views, groups)
    write_json(dest / 'primary_lock.json', lock)
    folder = lambda seed: model.fold(model.src, np.random.default_rng(seed).permutation(model.test), outer=True)
    fold = folder(23961)
    if dataset == 'm2':
        model.generate(fold)
    out = readout(model, views, groups, rules, fold)
    # Canonical ordering of the complete anonymous target must reproduce exactly.
    other = folder(79231)
    for key in ('ids','target','x','bias','wear_score','crossing'):
        np.testing.assert_array_equal(getattr(fold,key), getattr(other,key))
    np.testing.assert_array_equal(fold.ref['ht'],other.ref['ht'])
    if dataset == 'phm':
        for stage, keys in [('events', ['event_force_resolution','entry_plus_force_resolution']),
                            ('duration',['extended_geometry_select']),('confirmation',['baseline','confirmed_primary'])]:
            with np.load(PHM / stage / f'C{held}' / 'predictions.npz') as archived:
                np.testing.assert_array_equal(out['test'], archived['test'])
                for seed in ('real',*incumbent.SEEDS):
                    for key in keys:
                        name=f'{key}_{seed}'
                        np.testing.assert_array_equal(out[name],archived[name],err_msg=name)
    np.savez_compressed(dest / 'predictions.npz', **out)
    write_json(dest / 'verification.json',dict(checked_target_permutations=[23961,79231],
        matched_phm_intermediates=dataset=='phm', test_files=len(model.test),
        labeled_source_tools=sorted(map(int,model.src.tool.unique())), script=digest(Path(__file__)),
        predictions=digest(dest/'predictions.npz')))
    print('Verified primary',dataset,held,len(model.test),lock['local_order'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset', choices=['m2','phm'])
    p.add_argument('held',type=int)
    arg=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        execute(arg.dataset, arg.held)
