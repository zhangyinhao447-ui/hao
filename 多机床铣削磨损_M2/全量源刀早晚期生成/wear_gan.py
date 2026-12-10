"""Source-only wear-conditioned interpolation and capacity-matched WGAN-GP readouts."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn

import m1_wear_turnpoints as curves
from m1_paired_residual_data import Q_FLOORS, Q_MATCH
from m1_paired_residual_gan import network

MINORITY = (0, 2)
STEPS = 180
CRITICS = 2
PER_STAGE = 16
NOISE = 8
GP = 10.
NEIGHBORS = 8


def wear_coordinates(meta):
    """Return position (micrometres) and rate (micrometres/min) at each source cut."""
    t = meta.cumulated_tool_contact_time.to_numpy(float)
    vb = meta.wear.to_numpy(float)
    coordinates = {key: np.empty((len(meta), 2)) for key in ("linear", "nonlinear")}
    diagnostics = {}
    for tool, group in meta.groupby("tool", sort=True):
        ids = group.sort_values("cumulated_tool_contact_time").index.to_numpy()
        models = curves.fits(t[ids], vb[ids])
        diagnostics[int(tool)] = {}
        for key, order in (("linear", 0), ("nonlinear", 2)):
            model = models[order]
            segment = np.searchsorted(model["knots"], t[ids], side="right")
            coordinates[key][ids, 0] = curves.predicted(model, t[ids])
            coordinates[key][ids, 1] = np.array(model["slopes"])[segment]
            diagnostics[int(tool)][key] = {k: model[k] for k in ("knots", "vb", "slopes")}
    assert all(np.isfinite(v).all() and np.all(v[:, 1] > 0) for v in coordinates.values())
    return coordinates, diagnostics


def process_coordinates(q):
    center = np.median(q, axis=0)
    scale = np.maximum(np.quantile(q, .75, axis=0) - np.quantile(q, .25, axis=0),
                       [Q_FLOORS[0], Q_FLOORS[1] * center[1]])
    return (q - center) / scale


def middle_background(x, q, y, tool):
    # All middle runs are available. The two source tools contribute equally at each query.
    estimates = []
    for donor in np.unique(tool):
        ids = np.flatnonzero((tool == donor) & (y == 1))
        distances = cdist(q, q[ids])
        nearest = np.argsort(distances, axis=1, kind="stable")[:, :12]
        local = np.take_along_axis(distances, nearest, axis=1)
        weights = np.exp(-.5 * (local / np.maximum(local[:, -1:], .25)) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        estimates.append(np.einsum("nk,nkd->nd", weights, x[ids[nearest]]))
    return np.mean(estimates, axis=0)


@dataclass
class Draw:
    ref: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fraction: np.ndarray


class Matches:
    """Match a measured reference to two different source tools, excluding itself."""
    def __init__(self, q, wear, y, tool):
        self.y = y
        self.options = np.zeros((len(y), 2, NEIGHBORS), dtype=int)
        self.counts = np.zeros((len(y), 2), dtype=int)
        for stage in MINORITY:
            rows = np.flatnonzero(y == stage)
            for side, donor in enumerate(np.unique(tool)):
                pool = np.flatnonzero((y == stage) & (tool == donor))
                dq = cdist(q[rows], q[pool])
                dv = (wear[rows, 0, None] - wear[pool, 0]) / 10.
                dr = np.log(wear[rows, 1, None] / wear[pool, 1])
                cost = dq**2 + dv**2 + dr**2
                # Keeping both within half the process radius also bounds the endpoint pair.
                cost[(dq > Q_MATCH / 2) | (rows[:, None] == pool)] = np.inf
                nearest = np.argsort(cost, axis=1, kind="stable")[:, :NEIGHBORS]
                self.options[rows, side] = pool[nearest]
                self.counts[rows, side] = np.isfinite(np.take_along_axis(cost, nearest, axis=1)).sum(1)
        self.eligible = {s: np.flatnonzero((y == s) & np.all(self.counts > 0, axis=1))
                         for s in MINORITY}
        assert all(len(v) > 0 for v in self.eligible.values())

    def draw(self, numbers, rng):
        ref = np.concatenate([rng.choice(self.eligible[s], n, replace=n > len(self.eligible[s]))
                              for s, n in zip(MINORITY, numbers)])
        ranks = (rng.random((len(ref), 2)) * self.counts[ref]).astype(int)
        ends = self.options[ref[:, None], np.arange(2), ranks]
        return Draw(ref, ends[:, 0], ends[:, 1], rng.uniform(.2, .8, size=(len(ref), 1)))


class SourceBank:
    def __init__(self, x, meta, q, wear):
        self.x = x
        self.y = meta.stage_code.to_numpy(int)
        self.tool = meta.tool.to_numpy(int)
        self.q = process_coordinates(q)
        self.background = middle_background(x, self.q, self.y, self.tool)
        self.residual = x - self.background
        self.plans = {key: Matches(self.q, v, self.y, self.tool) for key, v in wear.items()}
        self.controls = {}
        for key, v in wear.items():
            # Fixed physical units keep a near-constant straight-line slope near constant.
            self.controls[key] = np.column_stack([np.eye(3)[self.y], self.q, (v[:, 0] - 75.) / 50.,
                                                   np.log(v[:, 1]), self.background])
        self.limit = np.maximum(.5 * np.stack([np.std(self.residual[self.y == s], axis=0)
                                               for s in range(3)]), 1e-4)
        self.scale = np.r_[np.full(3, 1 / np.sqrt(3)), np.full(x.shape[1] - 3, 1 / np.sqrt(x.shape[1]-3))]
        for s in MINORITY:
            np.testing.assert_array_equal(self.plans["linear"].eligible[s], self.plans["nonlinear"].eligible[s])

    def interpolate(self, draw):
        return (self.background[draw.ref] + (1 - draw.fraction) * self.residual[draw.left]
                + draw.fraction * self.residual[draw.right])

    def tensors(self, draw, conditioning):
        ids = draw.ref
        arrays = (self.interpolate(draw), self.controls[conditioning][ids],
                  self.limit[self.y[ids]], self.x[ids])
        return [torch.as_tensor(a, dtype=torch.float32) for a in arrays]


class Generator(nn.Module):
    def __init__(self, dim, controls, serial):
        super().__init__()
        self.serial = serial
        inputs = dim + controls + NOISE
        self.mean = network(inputs, 3)
        self.core = network(inputs + 3, dim - 3)
        for head in (self.mean, self.core):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, anchor, cond, limit, z, permutation=None):
        inputs = torch.cat([anchor, cond, z], dim=1)
        delta = limit[:, :3] * self.mean(inputs).tanh()
        means = anchor[:, :3] + delta
        if self.serial:
            link = means if permutation is None else anchor[:, :3] + delta[permutation]
        else:
            # Parallel heads see the same noise and anchors. There is no path from the mean head.
            link = anchor[:, :3] + limit[:, :3] * z[:, :3].tanh()
        core = anchor[:, 3:] + limit[:, 3:] * self.core(torch.cat([inputs, link], dim=1)).tanh()
        return torch.cat([means, core], dim=1)


def critic_loss(critic, real, fake, cond):
    u = torch.rand(len(cond), 1)
    mixture = (u * real + (1 - u) * fake).requires_grad_(True)
    value = critic(torch.cat([mixture, cond], dim=1))
    gradient, = torch.autograd.grad(value.sum(), mixture, create_graph=True)
    gp = (gradient.norm(dim=1) - 1).square().mean()
    gap = critic(torch.cat([real, cond], 1)).mean() - critic(torch.cat([fake, cond], 1)).mean()
    return GP * gp - gap


def moment_loss(fake, real):
    a, b = (v.reshape(2, PER_STAGE, -1) for v in (fake, real))
    da, db = (v - v.mean(1, keepdim=True) for v in (a, b))
    cross = (da[:, :, :3].transpose(1, 2) @ da[:, :, 3:]
             - db[:, :, :3].transpose(1, 2) @ db[:, :, 3:]) / PER_STAGE
    return ((a.mean(1) - b.mean(1)).square().sum(1).mean()
            + (da.square().mean(1) - db.square().mean(1)).abs().sum(1).mean()
            + cross.square().sum((1, 2)).mean())


def generate(bank, plan_name, condition_name, draw, seed, serial, adversarial=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = bank.x.shape[1]
    n_controls = bank.controls[condition_name].shape[1]
    model = Generator(width, n_controls, serial)
    mean_critic = network(3 + n_controls, 1)
    joint_critic = network(width + n_controls, 1)
    critics = nn.ModuleList([mean_critic, joint_critic])
    go = torch.optim.Adam(model.parameters(), lr=.0003, betas=(0., .9))
    co = torch.optim.Adam(critics.parameters(), lr=.0004, betas=(0., .9))
    scale = torch.tensor(bank.scale, dtype=torch.float32)
    dlosses, glosses = [], []
    for _ in range(STEPS):
        for _ in range(CRITICS):
            train = bank.plans[plan_name].draw((PER_STAGE, PER_STAGE), rng)
            anchor, c, limit, real = bank.tensors(train, condition_name)
            with torch.no_grad():
                fake = model(anchor, c, limit, torch.randn(len(c), NOISE))
            dloss = (critic_loss(mean_critic, real[:, :3] * scale[:3], fake[:, :3] * scale[:3], c)
                     + critic_loss(joint_critic, real * scale, fake * scale, c)) / 2
            co.zero_grad(set_to_none=True)
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake = model(anchor, c, limit, torch.randn(len(c), NOISE))
        adv = -(joint_critic(torch.cat([fake * scale, c], 1)).mean()
                + mean_critic(torch.cat([fake[:, :3] * scale[:3], c], 1)).mean()) / 2
        # The ablation trains the critics on the identical schedule and mutes only their gradient to G.
        objective = adv if adversarial else 0. * adv
        loss = objective + .5 * moment_loss(fake * scale, real * scale) + .1 * ((fake-anchor)*scale).square().sum(1).mean()
        go.zero_grad(set_to_none=True)
        loss.backward()
        go.step()
        critics.requires_grad_(True)
        dlosses.append(dloss.item())
        glosses.append(loss.item())
    with torch.no_grad():
        anchor, c, limit, _ = bank.tensors(draw, condition_name)
        noise = torch.randn(len(c), NOISE, generator=torch.Generator().manual_seed(seed + 719))
        fake = model(anchor, c, limit, noise)
        # Shuffle only the actual first-stage correction, within each generated wear stage.
        perm = np.arange(len(c))
        for stage in MINORITY:
            ids = np.flatnonzero(bank.y[draw.ref] == stage)
            perm[ids] = np.roll(ids, 1)
        changed = model(anchor, c, limit, noise, torch.tensor(perm))
        link_rms = (fake[:, 3:] - changed[:, 3:]).square().mean().sqrt().item()
        generated = fake.numpy().astype(float)
    assert np.isfinite(generated).all() and np.isfinite(dlosses + glosses).all()
    assert np.all(np.abs(generated - bank.interpolate(draw)) <= limit.numpy() + 2e-5)
    log = dict(generator_parameters=sum(p.numel() for p in model.parameters()),
               critic_parameters=sum(p.numel() for p in critics.parameters()), steps=STEPS,
               critic_steps=STEPS*CRITICS, critic_loss_tail=np.mean(dlosses[-20:]),
               generator_loss_tail=np.mean(glosses[-20:]), shuffled_link_core_rms=link_rms,
               mean_correction_rms=float(np.sqrt(np.mean((generated[:, :3]-anchor[:, :3].numpy())**2))),
               core_correction_rms=float(np.sqrt(np.mean((generated[:, 3:]-anchor[:, 3:].numpy())**2))))
    return generated, log
