"""Post-score diagnosis only. This file and its output are never read by a training script."""
from itertools import combinations
import json

import numpy as np
import pandas as pd

from observations import HERE, PREPARED, digest


def audit_variant(truth, family, name):
    result = []
    for tool in (1, 4, 6):
        folder = HERE / family / f'C{tool}'
        receipt = json.loads((folder / 'receipt.json').read_text(encoding='utf8'))
        assert receipt['outputs']['predictions.npz'] == digest(folder / 'predictions.npz')
        with np.load(folder / 'predictions.npz') as f:
            idx = f['test']
            order = np.argsort(f['h'], kind='stable')
            sensor_rank = f['h'][order]
            pred = f[name + '_42'][order]
            for s in ('2026', '3407'):
                np.testing.assert_array_equal(pred, f[name + '_' + s][order])
        assert np.all(np.diff(pred) >= 0) and (truth.loc[idx, 'tool'] == tool).all()
        y = truth.loc[idx, 'stage_code'].to_numpy()[order]
        n = len(y)
        sensor_bounds = np.array([(pred < k).sum() for k in (1, 2)])
        optical_counts = np.array([(y < k).sum() for k in (1, 2)])
        def hits(bounds):
            positions = np.asarray(bounds)
            # A tie at a proposed cut is assigned as one sensor state, using
            # exactly the same midpoint and digitize convention as the classifier.
            threshold = (sensor_rank[positions-1] + sensor_rank[positions]) / 2
            q = np.digitize(sensor_rank, threshold)
            return int(np.count_nonzero(q == y))
        assert hits(sensor_bounds) == int(np.count_nonzero(pred == y))
        grid = [(a,b) for a,b in combinations(range(40, n-40+1, 4), 2) if b-a >= 40]
        best = max(hits(pair) for pair in grid)
        result.append(dict(experiment=family, model=name, tool=tool, predicted_early_end=int(sensor_bounds[0]), predicted_middle_end=int(sensor_bounds[1]),
                           measured_early_count=int(optical_counts[0]), measured_early_middle_count=int(optical_counts[1]),
                           measured=hits(sensor_bounds), exact_first_only=hits((optical_counts[0], sensor_bounds[1])),
                           exact_second_only=hits((sensor_bounds[0], optical_counts[1])),
                           exact_two=hits(optical_counts), oracle_grid_best=best, total=n))
    return result


def audit():
    truth = pd.read_csv(PREPARED / 'cuts.csv', usecols=['signal_row', 'stage_code', 'tool']).set_index('signal_row')
    variants = [('resolution', 'entry_risk_average'), ('events', 'event_force_resolution')]
    result = [row for family, name in variants for row in audit_variant(truth, family, name)]
    frame = pd.DataFrame(result)
    frame.to_csv(HERE / '排序与两处分界离线诊断.csv', index=False, encoding='utf-8-sig')
    print(frame.to_string(index=False))


if __name__ == '__main__':
    audit()
