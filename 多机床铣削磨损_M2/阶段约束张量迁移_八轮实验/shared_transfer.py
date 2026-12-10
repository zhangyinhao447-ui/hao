"""Real-only, mode-wise tensor transfer. Target input is an anonymous feature array."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
sys.path.insert(0, str(M2 / "全量源刀早晚期生成"))
import run_experiment as old
from tucker_core import mode_product

OUT = HERE / "results"
GRID_W = np.arange(11) / 20
BLOCK_STEPS = 24
LR = 0.002
STAGE_WEIGHT = 0.15


def params(held):
    spec = json.loads((old.archive.OUT / "selected.json").read_text(encoding="utf-8"))[str(held)]
    keys = tuple(tuple(a[1:3]) for a in (spec["mean_config"], spec["base_configs"][0]))
    return spec, keys, tuple(spec["base_configs"][0][3])


def data():
    meta = pd.read_csv(old.PACKED / "per_tool_wear_stage_labels.csv")
    mu = np.load(old.PACKED / "force_means.npy")
    tensor = np.load(old.FLUCTUATION, mmap_mode="r")
    assert tensor.shape == (2784, 3, 66, 8) and mu.shape == (2784, 3)
    assert meta.file.is_unique and np.array_equal(meta.signal_row, np.arange(2784))
    return meta, mu, tensor


def readout(source, target, labels, keys):
    return old.score_heads(source, target, labels, np.ones(len(labels)), keys)


def fuse(scores, weight):
    return (1 - weight) * scores[0] + weight * scores[1]


def weighted_scale(x, v, weight):
    scaler = StandardScaler().fit(x, sample_weight=weight)
    return scaler.transform(x), scaler.transform(v), scaler


def tensors_for_fold(mean, tensor, tr, ev, labels, domains, rank):
    w = old.base.weights(pd.DataFrame(dict(label=labels, rpm=domains)))
    a = tensor[tr].astype(np.float64)
    variance = np.average((a - np.average(a, axis=0, weights=w)) ** 2, axis=0, weights=w).mean(2)
    relative_scale = np.sqrt(variance[:, :65].mean(1) / np.maximum(variance[:, -1], 1e-12))
    source, target = tensor[tr].copy(), tensor[ev].copy()
    source[:, :, -1] *= relative_scale[None, :, None]
    target[:, :, -1] *= relative_scale[None, :, None]
    fitted = old.base.SoftBalancedTucker(rank, balance=1., class_weight=0., iterations=4).fit(source, labels, domains)
    sm, tm, ms = weighted_scale(mean[tr].astype(float), mean[ev].astype(float), w)
    tm = tm.astype(np.float32).astype(float)
    sc, tc, _ = weighted_scale(fitted.transform(source), fitted.transform(target), w)
    baseline = (np.column_stack((sm, sc)), np.column_stack((tm, tc.astype(np.float32))))
    def standardized(a):
        return torch.tensor((a - fitted.mean_) / fitted.scale_[None, :, None, None], dtype=torch.float32)
    return SimpleNamespace(s=standardized(source), t=standardized(target), factors=fitted.factors_,
                           mu=sm, target_mu=tm, weights=w, baseline=baseline,
                           preprocess=dict(relative_scale=relative_scale, tensor_center=fitted.mean_,
                                           channel_scale=fitted.scale_, mean_center=ms.mean_, mean_scale=ms.scale_))


def project(x, bases):
    # Each factor is (old dimension, new dimension). Batch dimension is never mixed.
    for axis, basis in enumerate(bases, 1):
        x = (x.movedim(axis, -1) @ basis).movedim(-1, axis)
    return x.flatten(1)


class SharedTucker(nn.Module):
    def __init__(self, factors):
        super().__init__()
        self.basis_raw = nn.ParameterList([nn.Parameter(torch.tensor(u.copy(), dtype=torch.float32)) for u in factors])
        self.map_raw = nn.ParameterList([nn.Parameter(torch.zeros((len(u), len(u)))) for u in factors])

    def factors(self):
        shared, maps = [], []
        for raw, m in zip(self.basis_raw, self.map_raw):
            q, r = torch.linalg.qr(raw)
            shared.append(q * torch.where(r.diag() < 0, -1., 1.))
            skew = m - m.T
            ident = torch.eye(len(m))
            maps.append(torch.linalg.solve(ident - skew, ident + skew))
        # For column-vector convention A_M applies M; source projection uses U^T M.
        return [m.T @ q for m, q in zip(maps, shared)], shared, maps


def core_coordinates(model, f):
    with torch.no_grad():
        so, ta, maps = model.factors()
        c, v, scale = weighted_scale(project(f.s, so).numpy().astype(float),
                                      project(f.t, ta).numpy().astype(float), f.weights)
        state = {**f.preprocess, "core_center": scale.mean_, "core_scale": scale.scale_}
        for j, (m, u) in enumerate(zip(maps, ta)):
            state[f"M{j+1}"] = m.numpy().copy()
            state[f"U{j+1}"] = u.numpy().copy()
    return np.column_stack((f.mu, c)), np.column_stack((f.target_mu, v)), state


def screen(source, target, y, scores, fraction):
    order = old.anonymous_order(target[:, :3], target[:, 3:])
    v, sc = target[order], scores[:, order]
    graph = old.feature_graph({"flat": {"aligned_real": source[:, :3], "source_fitted": {"real_weights": np.ones(len(y))}},
                               "core": {"aligned_real": source[:, 3:]}},
                              {"flat": v[:, :3], "core": v[:, 3:]}, .5)
    soft = old.refine_soft_labels(graph, y, old.soft_scores(sc.mean(0)), mixing=.5, steps=20)
    ids, pseudo, conf = old.select_joint_pseudo(sc[0], sc[1], soft, fraction)
    return order[ids], pseudo, conf


def fit_shared(f, labels, domains, keys, conditional):
    """Same batches/objective/initialization for D and E except conditional class-centre term."""
    model = SharedTucker(f.factors)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(3817)
    cells = {(d, k): np.flatnonzero((domains == d) & (labels == k))
             for d in np.unique(domains) for k in range(3)}
    centers = torch.stack([torch.stack([f.s[idx].mean(0) for (d, c), idx in cells.items() if c == k]).mean(0)
                           for k in range(3)])
    diff = centers[[0, 1, 0]] - centers[[1, 2, 2]]
    contrast_energy = diff.flatten(1).square().sum(1).clamp_min(1e-6)
    # Index order for stochastic target reconstruction depends only on features.
    order = old.anonymous_order(f.target_mu, f.baseline[1][:, 3:])
    history, traces = [], []
    for block in range(3):
        supported, target_centers = [], []
        if conditional and block:
            x, v, _ = core_coordinates(model, f)
            ids, pseudo, conf = screen(x, v, labels, readout(x, v, labels, keys), (.25, .5)[block - 1])
            traces.append(dict(round=block, ids=ids.tolist(), labels=pseudo.tolist(), confidence=conf.tolist()))
            for k in range(3):
                sel = ids[pseudo == k]
                if len(sel) >= 3:
                    supported.append(k)
                    target_centers.append(f.t[sel].mean(0))
        for step in range(BLOCK_STEPS):
            si = np.concatenate([rng.choice(idx, 12) for idx in cells.values()])
            ti = order[rng.integers(len(order), size=len(si))]
            so, ta, maps = model.factors()
            xs, xt = f.s[si], f.t[ti]
            def residual_fraction(x, factors):
                return 1 - project(x, factors).square().sum() / x.square().sum().clamp_min(1e-6)
            reco = .5 * (residual_fraction(xs, so) + residual_fraction(xt, ta))
            sep = 1 - (project(diff, so).square().sum(1) / contrast_energy).mean()
            regular = sum((m - torch.eye(len(m))).square().sum() / len(m) for m in maps)
            stage = torch.zeros(())
            if supported:
                a = project(centers[supported], so)
                b = project(torch.stack(target_centers), ta)
                stage = (a - b).square().sum(1).mean() / contrast_energy.mean()
            loss = reco + .15 * sep + .05 * regular + STAGE_WEIGHT * stage
            opt.zero_grad()
            loss.backward()
            opt.step()
        history.append([float(z.detach()) for z in (reco, sep, regular, stage, loss)])
    x, v, state = core_coordinates(model, f)
    assert np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(history).all()
    return x, v, state, history, traces


def encode_raw(tensor, mean, state, source):
    raw = tensor.copy()
    raw[:, :, -1] *= state["relative_scale"][None, :, None]
    z = (raw - state["tensor_center"]) / state["channel_scale"][None, :, None, None]
    for j in range(1, 4):
        mat = state[f"U{j}"].T
        if source:
            mat = mat @ state[f"M{j}"]
        z = mode_product(z, mat, j)
    c = (z.reshape(len(z), -1) - state["core_center"]) / state["core_scale"]
    mu = (mean - state["mean_center"]) / state["mean_scale"]
    return np.column_stack((mu, c))
