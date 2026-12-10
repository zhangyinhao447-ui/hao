"""Rerun the four fixed PHM arms in a clean output directory. No target supervision."""
import argparse
import hashlib
import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent
WORK = OUT.parent
ORIGINAL = WORK / 'PHM2010_四组跨刀消融'
CURRENT = WORK / 'PHM2010_切削行程与分界'
PREPARED = ORIGINAL / 'prepared'
STEPS = ('events', 'duration', 'ordering', 'confirmation')
SEEDS = (42, 2026, 3407)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


@contextmanager
def blind_target(held):
    read = pd.read_csv
    index = PREPARED / 'cuts.csv'
    hidden = read(index, usecols=['tool']).tool.to_numpy() == held
    fields = {'wear', 'flute_1', 'flute_2', 'flute_3', 'run', 'stage_code'}
    seen = []

    def censored(path, *args, **kwargs):
        table = read(path, *args, **kwargs)
        if isinstance(path, (Path, str)) and Path(path).resolve() == index:
            columns = sorted(fields.intersection(table.columns))
            for col in columns:
                value = -100000 if pd.api.types.is_integer_dtype(table[col]) else np.nan
                table.loc[hidden, col] = value
            seen.append(columns)
        return table

    with patch.object(pd, 'read_csv', censored):
        yield seen
    assert any({'wear', 'run', 'stage_code'}.issubset(cols) for cols in seen)


def source_arms(held):
    sys.path.insert(0, str(ORIGINAL))
    import phm_four
    with patch.object(phm_four, 'HERE', OUT), blind_target(held) as seen:
        phm_four.fit(held)
    fold = OUT / 'results' / f'C{held}'
    for s in SEEDS:
        with np.load(fold / f'seed_{s}.npz') as actual, np.load(ORIGINAL / 'results' / f'C{held}' / f'seed_{s}.npz') as archived:
            assert set(actual.files) == set(archived.files)
            for k in actual.files:
                np.testing.assert_array_equal(actual[k], archived[k])
            np.testing.assert_array_equal(actual['mean_common'], actual['mean_plain'])
    save(fold / 'replay.json', dict(held=held, masked=seen, seeds=SEEDS, predictions_and_generator_outputs_identical=True))


class ReplayPaths:
    # Fixed input data and upstream checkpoints retain their original paths.
    # All four decision steps read each other's new outputs and write to OUT.
    parent = WORK

    def __truediv__(self, key):
        return (OUT if key in STEPS else CURRENT) / key


def full_arm(held):
    sys.path.insert(0, str(CURRENT))
    import verify_generation
    with patch.object(verify_generation, 'HERE', OUT):
        verify_generation.check(held)
    print(f'C{held} complete-model generator replayed', flush=True)
    for step in STEPS:
        module = importlib.import_module(f'run_{step}')
        with patch.object(module, 'HERE', ReplayPaths()), blind_target(held) as seen:
            module.run(held, scramble=813031)
        fold = OUT / step / f'C{held}'
        # Compare by cut after training and inference on a fresh permutation.
        with np.load(fold / 'predictions.npz') as actual, np.load(CURRENT / step / f'C{held}' / 'predictions.npz') as archived:
            assert set(actual.files) == set(archived.files)
            for key in actual.files:
                if np.issubdtype(actual[key].dtype, np.integer):
                    np.testing.assert_array_equal(actual[key], archived[key])
                else:
                    np.testing.assert_allclose(actual[key], archived[key], rtol=1e-12, atol=1e-10)
        save(fold / 'replay.json', dict(model=sha(fold / 'receipt.json'), masked=seen, shuffle=813031,
             compared_to=str(CURRENT / step / f'C{held}'), all_decisions_identical=True))
        print(f'C{held} {step} predictions verified', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=('source', 'full'))
    p.add_argument('held', type=int, choices=(1, 4, 6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        (source_arms if args.group == 'source' else full_arm)(args.held)
