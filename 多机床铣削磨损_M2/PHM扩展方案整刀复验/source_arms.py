"""Retrain the locked M2 source-only arms in this experiment's own directory."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / '四组递进消融'))
import run_comparison as m2


def run(held):
    root = OUT / 'source'
    root.mkdir(exist_ok=True)
    with patch.object(m2, 'OUT', root):
        m2.fit_fold(held)
    for seed in m2.SEEDS:
        name = f'fold_T{held}_s{seed}.npz'
        with np.load(root / name) as new, np.load(m2.OUT / name) as archived:
            for key in ('te', 'tr', 'mean_common', 'tucker_common', 'generated_common', 'full_common', 'features_original', 'protected_core'):
                np.testing.assert_array_equal(new[key], archived[key])
    print('Fresh source arms match original M2 settings and predictions', held, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('held', type=int, choices=(4, 5, 6))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held)
