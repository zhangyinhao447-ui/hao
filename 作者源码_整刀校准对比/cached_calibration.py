"""Replay the readout from sealed fold coordinates without rebuilding upstream features."""
import argparse
import ast
import hashlib
import json
import pickle
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from original_hi import ROOT, digest, dump
from unified import SEEDS

WORK = ROOT.parent
REF = WORK / '多机床铣削磨损_M2/PHM扩展方案整刀复验'
PACK = REF.parent / 'one_slice_per_run'
PHM = WORK / 'PHM2010_切削行程与分界'
CURVE = WORK / 'PHM2010_分刃曲线迁移'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def native(path, names, **context):
    """Compile original definitions verbatim, omitting imports for raw-feature reconstruction."""
    source = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    selected = []
    for name in names.split():
        nodes = source.body
        if '.' in name:
            owner, name = name.split('.')
            nodes = next(n for n in nodes if getattr(n, 'name', None) == owner).body
        selected.append(next(n for n in nodes if getattr(n, 'name', None) == name))
    environment = dict(np=np, **context)
    exec(compile(ast.Module(selected, type_ignores=[]), str(path), 'exec'), environment)
    return SimpleNamespace(**{n.name: environment[n.name] for n in selected})


class FoldReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('incumbent', 'Fold'):
            return SimpleNamespace
        return super().find_class(module, name)


def key(table):
    return tuple(sorted(map(int, table.tool.unique())))


def m2_inputs(held, reference):
    split = native(REF / 'strict_source.py', 'split', pd=pd, PACK=PACK).split
    train, test = split(held)
    choices = read(reference / 'upstream_lock.json')
    selection = read(REF / 'strict_source' / f'T{held}' / 'selection.json')
    model = SimpleNamespace(src=train, test=test, mu=np.load(PACK/'force_means.npy'),
                            keys=tuple(map(tuple, selection['keys'])), cfg=selection['cfg'],
                            pair_gain=choices['crossing_gain'], wear_gain=choices['wear_choice'][1])
    stacks = {k: [] for k in ('entry', 'response', 'event', 'row', 'wave_hash')}
    for tool in (4, 5, 6):
        file = REF / 'measurements' / f'T{tool}.npz'
        sign = read(file.with_suffix('.json'))
        assert digest(file) == sign['sha256'] and digest(REF/'measure.py') == sign['script']
        with np.load(file) as batch:
            for name in stacks:
                stacks[name].append(batch[name])
    arrays = {k: np.concatenate(v) for k, v in stacks.items()}
    np.testing.assert_array_equal(arrays['row'], np.arange(len(model.mu)))
    views = {k+'_force': arrays[k] for k in ('entry', 'response', 'event')}
    return model, views, arrays['wave_hash']


def phm_inputs(held):
    prepared = WORK/'PHM2010_四组跨刀消融/prepared'
    index = pd.read_csv(prepared/'cuts.csv',usecols=['tool','signal_row'])
    test = index.loc[index.tool==held,'signal_row'].to_numpy()
    train = pd.read_csv(prepared/'cuts.csv',skiprows=(1+test).tolist(),
                        usecols=['tool','signal_row','stage_code','wear','run'])
    np.testing.assert_array_equal(train.signal_row, index.loc[index.tool!=held,'signal_row'])
    assert (len(train),len(test)) == (630,315) and held not in train.tool.unique()
    options = read(prepared.parent/'results'/f'C{held}'/'fold.json')
    model = SimpleNamespace(src=train, test=test, keys=tuple(map(tuple,options['keys'])), cfg=options['lock'],
        mu=np.load(prepared/'means.npy',mmap_mode='r'),
        pair_gain=read(CURVE/'transition'/f'C{held}'/'lock.json')['chosen'],
        wear_gain=read(CURVE/'increments'/f'C{held}'/'lock.json')['selected'][1])
    take = native(PHM/'engagement.py','views').views
    with np.load(PHM/'engagement.npz') as edge, np.load(PHM/'phase_events.npz') as events:
        response = edge['responses']
        views = dict(entry_force=take(response,'force','levels'),
                     response_force=take(response,'force','difference'),event_force=events['force'])
    groups = np.array([hashlib.sha256(w.tobytes()).hexdigest() for w in np.load(prepared/'waves.npy',mmap_mode='r')])
    return model, views, groups


def replay(method, held, seeds, verify_only=False, dataset='M2'):
    geometry_path = ROOT / 'geometry' / dataset / str(held) / 'source_geometry.pkl'
    receipt = read(geometry_path.with_suffix('.json'))
    reference = REF / ('expanded' if dataset=='M2' else 'reference') / f'{dataset.lower()}_{held}'
    assert digest(geometry_path) == receipt['sha256']
    assert digest(reference / 'predictions.npz') == receipt['reference_sha']
    with geometry_path.open('rb') as stream:
        geometry = FoldReader(stream).load()
    model, views, groups = m2_inputs(held, reference) if dataset=='M2' else phm_inputs(held)
    train, test = model.src, model.test

    curve = native(CURVE/'curve_evidence.py', 'geometry projection',
                   lru_cache=lru_cache, combinations=combinations)
    hist = native(PHM/'history_calibration.py', 'schedules sample labels', lru_cache=lru_cache, ce=curve)
    decode = native(PHM/'incumbent.py', 'decode').decode
    cal = native(PHM/'resolution_calibration.py', 'rank_decision risk_table learn classify',
                 hist=hist, decode=decode, MIX=(.25,.5,.75,1.))
    cal.MIX = (.25,.5,.75,1.)
    stage = native(PHM/'stage_duration.py', 'proposals choose', hist=hist)
    ordering = native(PHM/'local_order.py', 'ranks ordering_loss choose', rankdata=rankdata)
    confirmation = native(PHM/'run_confirmation.py', 'group_scores fixed_counts')
    duration = native(PHM/'run_duration.py', 'fractions scenarios assign', cal=cal)
    independent = native(CURVE/'independent_boundaries.py', 'normalize scores')
    crossing = native(CURVE/'transition_pairs.py', 'choose')
    knots = native(WORK/'PHM2010_迁移诊断与修正/ordinal.py', 'score_knots').score_knots
    classifier = SimpleNamespace()
    compute = native(PHM/'incumbent.py', 'Incumbent.score', classifier=classifier,
                     decode=decode, crossing=crossing, ib=independent, score_knots=knots).score
    def fold(table, ids):
        f = geometry[key(table)][0]
        np.testing.assert_array_equal(np.sort(f.ids), np.sort(ids))
        return f
    model.fold = fold
    def cached(table, f, index):
        entry = geometry[key(table)]
        assert f is entry[0]
        return entry[index]
    primary = native(REF/'primary.py', 'fit_rules readout',
                     cal=cal, stage_duration=stage, local_order=ordering, incumbent=SimpleNamespace(SEEDS=()),
                     observe=lambda v,t,f: cached(t,f,1), scores=lambda m,t,f,p: cached(t,f,2),
                     **vars(confirmation), **vars(duration))
    outer = geometry[key(train)][0]
    restore = np.argsort(outer.ids)
    for seed in seeds:
        base = ROOT/'unified'/method/dataset/f'held_{held}'/str(seed)
        lock = read(base/'source_lock.json')
        assert sorted(lock['source']) == list(key(train))
        logits = {}
        for k, (f, _, _) in geometry.items():
            tag = 'outer' if len(k)==2 else f'from_{k[0]}_'+lock['normalization']
            file = base/(tag+'.npz')
            assert digest(file) == read(file.with_suffix('.json'))['sha256']
            with np.load(file) as archive:
                np.testing.assert_array_equal(np.sort(f.ids), archive['ids'])
                values = archive[f"{lock['head']}_{lock['selected_epoch']}"]
                z = values[np.searchsorted(archive['ids'], f.ids)].astype(np.float64)
            logits[k] = (z, z.argmax(1))
        def score(table, f, requested_seed='real'):
            k = key(table)
            assert f is geometry[k][0] and requested_seed == 'real'
            classifier.original = lambda *args, **kwargs: logits[k]
            return compute(model, table, f, 'real')
        model.score = score
        rules, record = primary.fit_rules(model, views, groups)
        out = primary.readout(model, views, groups, rules, outer)
        data = dict(ids=test, direct=logits[key(train)][1][restore],
                    **{a[:-5]:b for a,b in out.items() if a.endswith('_real')})
        file = ROOT/'calibrated'/dataset/str(held)/f'{method}_{seed}.npz'
        if verify_only or file.exists():
            with np.load(file) as existing:
                assert set(existing.files) == set(data)
                for k in data:
                    np.testing.assert_array_equal(data[k], existing[k], err_msg=k)
            saved = read(file.with_suffix('.json'))
            assert digest(file) == saved['result']
            assert json.loads(json.dumps(record)) == saved['stage_rules']
            print('Exact replay of seven arrays and source rules', method, held, seed, flush=True)
        else:
            np.savez_compressed(file, **data)
            dump(file.with_suffix('.json'), dict(result=digest(file),source_lock=digest(base/'source_lock.json'),
                 shared_geometry=receipt['sha256'],input_class_scores=digest(base/'outer.npz'),
                 stage_rules=record,decoder=digest(REF/'primary.py'),cached_driver=digest(__file__)))
            print('Calibrated from sealed geometry', method, held, seed, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['CDAGAN','Hi-MDTCN'])
    parser.add_argument('held', type=int, choices=[1,4,5,6])
    parser.add_argument('--dataset', choices=['M2','PHM'], default='M2')
    parser.add_argument('--seeds', type=int, choices=SEEDS, nargs='+', default=SEEDS)
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        replay(args.method, args.held, args.seeds, args.verify_only,args.dataset)
