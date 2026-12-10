"""Apply the archived within-donor interpolation and GAN to a measured early-stage bank."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "完整方案诊断与修正_v1"
sys.path.insert(0, str(FIX))
from pair_readout import exp, gen, old, verified

OUT = HERE / "results"


def proportional_counts(counts, total):
    counts = np.asarray(counts, dtype=int)
    quota = counts * (total / counts.sum())
    allocated = np.floor(quota).astype(int)
    remainder = total - allocated.sum()
    allocated[np.argsort(-(quota - allocated), kind="stable")[:remainder]] += 1
    assert allocated.sum() == total
    return allocated


class EarlyBank(gen.LateBank):
    """Use genuine stage-0 rows and the original polynomial, endpoints, sampler and loss."""
    def __init__(self, features, records, conditions):
        if records.tool.nunique() != 1 or not (records.stage_code == 0).all():
            raise ValueError("An early bank must contain only real early samples from one source tool")
        self.x = features
        self.tool = int(records.tool.iloc[0])
        self.row = records.signal_row.to_numpy(int)
        self.time = records.cumulated_tool_contact_time.to_numpy(float)
        self.run = records.run.to_numpy(int)
        self.wear = records.wear.to_numpy(float)
        assert np.all(np.diff(self.time) > 0) and np.all(np.diff(self.run) > 0)
        self.q = gen.gan.process_coordinates(conditions)
        design = gen.polynomial((self.time - self.time[0]) / 60.)
        self.beta, _ = nnls(design, self.wear)
        self.rcoef, self.rbias, estimator_audit = gen.wear_estimator(features, self.wear)
        self.wear_sd = max(self.wear.std(), 1.)
        self.wear_center = self.wear.mean()
        self.glimit = np.maximum(.5 * features.std(0), 1e-4)
        self.scale = np.r_[np.full(3, 3**-.5), np.full(features.shape[1]-3, (features.shape[1]-3)**-.5)]
        fitted = self.curve(self.time)
        distance = cdist(self.q, self.q)
        run_gap = self.run[None, :] - self.run[:, None]
        allowed = ((run_gap > 0) & (run_gap <= gen.RUN_GAP) &
                   (fitted[None, :] - fitted[:, None] >= gen.MIN_SPAN) & (distance <= gen.Q_MAX))
        ends, refs = [], []
        for a, b in zip(*np.nonzero(allowed)):
            inner = np.arange(a+1, b)
            frac = (self.time[inner] - self.time[a]) / (self.time[b] - self.time[a])
            usable = inner[(frac >= .2) & (frac <= .8) & (distance[a, inner] <= gen.Q_MAX) &
                           (distance[b, inner] <= gen.Q_MAX)]
            if len(usable):
                ends.append((a, b))
                refs.append(usable)
        if not ends:
            raise ValueError(f"No eligible early source intervals on T{self.tool}")
        self.ends, self.refs = np.asarray(ends), refs
        self.details = dict(tool=self.tool, stage=0, real=len(features), eligible_intervals=len(ends),
                            real_critic_reference_count=len(np.unique(np.concatenate(refs))),
                            beta=self.beta.tolist(), wear_range_um=[float(self.wear.min()),float(self.wear.max())],
                            **estimator_audit)


def early_banks(x, train, y, source_records, process, held):
    np.testing.assert_array_equal(source_records.signal_row, train)
    np.testing.assert_array_equal(source_records.stage_code, y)
    donors = sorted(source_records.tool.unique())
    assert held not in donors and len(donors) == 2
    banks = []
    for donor in donors:
        ids = np.flatnonzero((source_records.tool.to_numpy() == donor) & (y == 0))
        ids = ids[np.argsort(source_records.run.to_numpy()[ids])]
        banks.append(EarlyBank(x[ids], source_records.iloc[ids], process[train[ids]]))
    amounts = [len(b.x) for b in banks]
    quotas = proportional_counts(amounts, int(np.ceil(sum(amounts) / 2)))
    draws = [b.draw(int(n), np.random.default_rng(51907 + held*97 + b.tool)) for b, n in zip(banks, quotas)]
    return banks, draws


def budget_matched_indices(donor, source_records, total):
    """Retain a predetermined prefix of each donor's randomly drawn original late samples."""
    counts = source_records[source_records.stage_code == 2].groupby("tool",sort=True).size()
    quotas = proportional_counts(counts.to_numpy(), total)
    keep = np.concatenate([np.flatnonzero(donor == tool)[:n] for tool, n in zip(counts.index, quotas)])
    assert len(keep) == total and len(np.unique(keep)) == total
    return keep
