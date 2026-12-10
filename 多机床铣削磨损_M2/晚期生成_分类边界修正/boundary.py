"""Source-only protection of the late SVM margin and donor wear score."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "晚期配对残差与窄带谱"
sys.path.insert(0, str(PREV))
from experiment import CAL, SEEDS, audit, local, metadata, save_arrays, digest
import compare as previous_metrics
from pair_readout import PAIRS, votes
from run_augmentation import fold_banks

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
FOLDS = (4, 5, 6)
GRID = [(mix,offset) for mix in (0., .5, 1.) for offset in (0., -.125, .125, -.25, .25)]


def table(name, rows):
    pd.DataFrame(rows).to_csv(HERE/name, index=False, encoding="utf-8-sig", float_format="%.11g")


class MarginSVM:
    """The same RBF OVO SVC and training-median normalization as the archived classifier."""
    def __init__(self, x, y, key):
        self.x = np.ascontiguousarray(x, dtype=float)
        self.norm = np.einsum("ij,ij->i", self.x, self.x)
        c, gamma = key
        self.factor = -gamma/x.shape[1]
        kernel = self.kernel(self.x, train=True)
        self.svc = SVC(kernel="precomputed", C=c, decision_function_shape="ovo", cache_size=180)
        self.svc.fit(kernel, y, sample_weight=np.ones(len(y)))
        np.testing.assert_array_equal(self.svc.classes_, [0,1,2])
        self.active = np.zeros(len(y), dtype=bool)
        self.active[self.svc.support_] = True
        self.train_raw = self.svc.decision_function(kernel)
        self.scale = np.array([max(1e-4, np.median(np.abs(self.train_raw[np.isin(y,pair),j])))
                               for j,pair in enumerate(PAIRS)])

    def kernel(self, query, train=False):
        dist = local.old.base.distances(np.ascontiguousarray(query, dtype=float), self.x, self.norm)
        if train:
            np.fill_diagonal(dist,0.)
        dist *= self.factor
        return np.exp(dist, out=dist)

    def raw(self, query):
        return self.svc.decision_function(self.kernel(query))


def decisions(normalized_margins, side, mix=0., offset=0.):
    score = votes(normalized_margins)
    late_vs_early = score[:,2]-score[:,0]
    late_vs_middle = (1-mix)*(score[:,2]-score[:,1])-mix*normalized_margins[:,2]
    return np.where((late_vs_early>0) & (late_vs_middle>offset),2,side)


def source_lock(held):
    return json.loads((CAL/"results"/"locked.json").read_text(encoding="utf8"))["folds"][str(held)]


def wear_projection(old, new, anchor, limit, coef):
    """Closest box-feasible core with the original donor's scalar wear score."""
    direction = np.asarray(coef,dtype=float)
    if np.linalg.norm(direction)==0:
        return new.copy()
    direction = direction/np.linalg.norm(direction)
    lo = np.minimum(anchor-limit,old)
    hi = np.maximum(anchor+limit,old)
    goal = old @ direction
    def candidate(mult):
        return np.clip(new+mult[:,None]*direction,lo,hi)
    low, high = -np.ones(len(old)), np.ones(len(old))
    for _ in range(80):
        too_high = candidate(low) @ direction > goal+1e-12
        too_low = candidate(high) @ direction < goal-1e-12
        if not (too_high.any() or too_low.any()):
            break
        low[too_high] *= 2
        high[too_low] *= 2
    for _ in range(64):
        mid = (low+high)/2
        move_up = candidate(mid) @ direction < goal
        low = np.where(move_up,mid,low)
        high = np.where(move_up,high,mid)
    out = candidate((low+high)/2)
    np.testing.assert_allclose((out-old)@direction,0.,rtol=0,atol=2e-10)
    return out


def protect(reference_head, old, candidate, n_real):
    """Keep old support vectors. Inactive late points may move only outside both unit margins."""
    active = reference_head.active[n_real:]
    assert len(active)==len(old)
    moved = np.zeros(len(old))
    accepted = np.zeros(len(old), dtype=bool)
    result = old.copy()
    for step in (1.,.5,.25,.125,.0625):
        ids = np.flatnonzero(~active & ~accepted)
        if not len(ids):
            break
        proposed = old[ids]+step*(candidate[ids]-old[ids])
        allowed = np.all(reference_head.raw(proposed)[:,1:] <= -1.001, axis=1)
        result[ids[allowed]] = proposed[allowed]
        moved[ids[allowed]] = step
        accepted[ids[allowed]] = True
    np.testing.assert_array_equal(result[active],old[active])
    if accepted.any():
        assert (reference_head.raw(result[accepted])[:,1:]<=-1.001+1e-10).all()
    return result, moved


def late_y(y,n):
    return np.r_[y, np.full(n,2,dtype=int)]


def fuse_margins(global_margin,core_margin,weight):
    return (1-weight)*global_margin+weight*core_margin
