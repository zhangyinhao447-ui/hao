"""Source-validated correction of the existing stage boundaries by covariance transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import stage_covariance
from incumbent import HERE, SEEDS, Incumbent, decode
from observations import digest
from run_travel import export


def proposals(table, fold):
    n = len(fold.ids)
    estimates = {}
    for view, columns in [('Tucker', slice(3, None)), ('joint', slice(None))]:
        risks = stage_covariance.evidence(fold.x[:, columns], fold.target[:, columns], table, fold)
        for estimator, risk in risks.items():
            for effective in (n / 12, n / 4):
                prob = np.exp(-.5 * effective * risk)
                estimates[f'{view}/{estimator}/{effective:.2f}'] = prob @ fold.knots / (prob.sum() * n)
            estimates[f'{view}/{estimator}/mode'] = fold.knots[np.argmin(risk)] / n
    return estimates


def proportions(p):
    return np.mean(p[:, None] < np.array([1, 2]), axis=0)


def selection(cases, modes):
    # Bias correction is validated on the opposite physical donor. Deployment bias
    # and reliability are then averaged across the two independent donor checks.
    options = [('prior', 0., False)]
    for key in cases[0][2]:
        if key.split('/')[0] in modes:
            options.extend((key, w, adjusted) for w in (.5, 1.) for adjusted in (False, True))
    errors, bias = [], []
    for k, mix, adjust in options:
        systematic = np.stack([truth - est[k] if adjust else np.zeros(2) for truth, _, est in cases])
        deviations = []
        for i, (truth, ref, est) in enumerate(cases):
            pred = ref if not mix else (1. - mix) * ref + mix * (est[k] + systematic[1 - i])
            deviations.append(abs(pred - truth))
        errors.append(deviations)
        bias.append(systematic.mean(0))
    risk = np.array(errors)
    grid_step = 4 / 315
    eligible = np.max(risk - risk[[0]], axis=1) <= grid_step + 1.e-12
    score = .5 * (risk.max(1) + risk.mean(1))
    # Equal prior probabilities for the covariance method and the SVM reference.
    # This avoids increasing a method's influence merely by listing more variants.
    selected, diagnostic = [], []
    for j in (0, 1):
        ok = np.flatnonzero(eligible[:, j])
        weight = np.exp(-(score[ok, j] - score[ok, j].min()) / grid_step)
        weight[ok != 0] /= max(len(ok) - 1, 1)
        weight /= weight.sum()
        selected.append([(options[i], bias[i][j], w) for i, w in zip(ok, weight)])
        diagnostic.append([dict(option=options[i], bias=float(bias[i][j]), weight=float(w),
                                donor_errors=risk[i, :, j].tolist()) for i, w in zip(ok, weight)])
    return selected, diagnostic


def predict(rule, fold, ref, bank, margin):
    prior = proportions(ref)
    target = np.zeros(2)
    for j, selected in enumerate(rule):
        target[j] = sum(weight * (prior[j] if not mix else
            (1. - mix) * prior[j] + mix * (bank[k][j] + bias))
            for (k, mix, _), bias, weight in selected)
    if np.allclose(prior, target, atol=1.e-10, rtol=0):
        return ref
    dist = np.sum((fold.knots - target * len(ref))**2, axis=1)
    tie = (margin - margin.min()) / max(np.ptp(margin), 1.e-7)
    return decode(fold.ref['ht'], fold.knots, -dist + 1.e-8 * tie)[0]


def run(held, scramble=91073, verify=False):
    model = Incumbent(held)
    table = model.src
    path = HERE / 'covariance' / f'C{held}'
    path.mkdir(exist_ok=True, parents=True)
    center = HERE / 'histories' / f'C{held}'
    extended = HERE / 'resolution' / f'C{held}'
    files = [Path(__file__), HERE / 'stage_covariance.py', HERE / 'incumbent.py', model.previous / 'receipt.json',
             model.generated / 'receipt.json', center / 'receipt.json', extended / 'receipt.json']
    signature = {str(p.relative_to(HERE.parent)): digest(p) for p in files}
    ready = path / 'receipt.json'
    if ready.exists():
        receipt = json.loads(ready.read_text(encoding='utf8'))
        assert receipt['signature'] == signature and all(digest(path / k) == v for k, v in receipt['outputs'].items())
        if not verify:
            return
    for parent in (center, extended):
        receipt = json.loads((parent / 'receipt.json').read_text(encoding='utf8'))
        assert all(digest(parent / k) == v for k, v in receipt['outputs'].items())
    cases = []
    for cutter in sorted(table.tool.unique()):
        donor = table[table.tool == cutter]
        valid = table[table.tool != cutter].set_index('signal_row')
        fold = model.fold(donor, valid.index.to_numpy())
        ref = model.score(donor, fold)[0]
        y = valid.loc[fold.ids, 'stage_code'].to_numpy()
        cases.append((proportions(y), proportions(ref), proposals(donor, fold)))
    rules, trace = {}, {}
    for mode, views in [('core', ('Tucker',)), ('joint', ('joint',)), ('both', ('joint', 'Tucker'))]:
        rules[mode], trace[mode] = selection(cases, views)
    lock = dict(source_tools=sorted(map(int, table.tool.unique())), source_rows=table.signal_row.to_list(),
                validation=trace, signature=signature)
    if verify:
        assert json.dumps(lock, sort_keys=True) == json.dumps(json.loads((path / 'lock.json').read_text(encoding='utf8')), sort_keys=True)
    else:
        export(path, 'lock.json', lock)
    fold = model.fold(table, np.random.default_rng(scramble).permutation(model.test), outer=True)
    restore = np.argsort(fold.ids)
    rows = np.argsort(restore)
    np.testing.assert_array_equal(fold.ids[restore], model.test)
    bank = proposals(table, fold)
    out = dict(test=model.test, h=fold.ref['ht'][restore])
    with np.load(center / 'predictions.npz') as central, np.load(extended / 'predictions.npz') as edges:
        for seed in ('real', *SEEDS):
            ref, _, margin = model.score(table, fold, seed)
            np.testing.assert_array_equal(ref[restore], central[f'baseline_{seed}'])
            out[f'baseline_{seed}'] = ref[restore]
            for view, initial in [('central', central[f'central_phase_full_{seed}']),
                                  ('entry', edges[f'entry_risk_average_{seed}'])]:
                for mode, rule in rules.items():
                    out[f'{view}_{mode}_{seed}'] = predict(rule, fold, initial[rows], bank, margin)[restore]
    if verify:
        with np.load(path / 'predictions.npz') as stored:
            assert set(stored.files) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(v, stored[k])
        return
    export(path, 'curves.json', dict(covariance={k: v.tolist() for k, v in bank.items()},
        generated={str(s): digest(model.generated / f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path / 'predictions.npz', **out)
    export(path, 'receipt.json', dict(signature=signature, outputs={k: digest(path / k) for k in ('lock.json', 'curves.json', 'predictions.npz')}))
    print('Sealed stage covariance', held, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('held', type=int, choices=(1, 4, 6))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
