"""Residual WGAN with a measured endpoint direction linking force to the Tucker core."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import wear_gan as original


FORCE_LOSS_WEIGHT = 1.0
CORE_LINK_SHARE = 0.5
PROJECTION_RIDGE = 1.0


def batch(bank, draw):
    anchor, cond, limit, real = bank.tensors(draw, "nonlinear")
    difference = bank.residual[draw.right] - bank.residual[draw.left]
    direction = torch.as_tensor(difference, dtype=anchor.dtype) / limit
    fraction = torch.as_tensor(draw.fraction, dtype=anchor.dtype)
    return anchor, cond, limit, direction, fraction, real


def core_step(innovation, direction, fraction):
    force_difference = direction[:, :3]
    denominator = force_difference.square().sum(1, keepdim=True) + PROJECTION_RIDGE
    displacement = (innovation * force_difference).sum(1, keepdim=True) / denominator
    displacement = (fraction + displacement).clamp(0, 1) - fraction
    return torch.tanh(displacement * direction[:, 3:])


class ConditionalGenerator(original.Generator):
    def forward(self, anchor, cond, limit, z, direction, fraction, exchange=None, disconnect=False):
        inputs = torch.cat((anchor, cond, z), dim=1)
        means = anchor[:, :3] + limit[:, :3] * self.mean(inputs).tanh()
        innovation = (means - anchor[:, :3]) / limit[:, :3] if self.serial else z[:, :3].tanh()
        if exchange is not None:
            innovation = innovation[exchange]
        if disconnect:
            innovation = torch.zeros_like(innovation)
        d = direction[:, :3]
        unit_direction = d / torch.sqrt(1.0 + d.square().sum(1, keepdim=True))
        free = self.core(torch.cat((inputs, unit_direction), dim=1)).tanh()
        linked = core_step(innovation, direction, fraction)
        core = anchor[:, 3:] + limit[:, 3:] * ((1.0 - CORE_LINK_SHARE) * free + CORE_LINK_SHARE * linked)
        return torch.cat((means, core), dim=1)


def exchange_within_stage(y):
    permutation = np.arange(len(y))
    for stage in original.MINORITY:
        ids = np.flatnonzero(y == stage)
        permutation[ids] = np.roll(ids, 1)
    return torch.as_tensor(permutation, dtype=torch.long)


def rms(value):
    a = np.asarray(value, dtype=float)
    return float(np.sqrt(np.mean(a ** 2)))


def diagnostics(fake, anchor, limit, permutation):
    diff = fake - anchor
    force, core = diff[:, :3], diff[:, 3:]
    return dict(force_rms=rms(force), exchanged_force_rms=rms(force - force[permutation]),
                core_rms=rms(core), force_saturated=float(np.mean(np.abs(force / limit[:, :3]) > .95)),
                core_saturated=float(np.mean(np.abs(core / limit[:, 3:]) > .95)))


def reference_test(bank, draw):
    """Does the fixed endpoint direction predict the distinct source reference better with its own force?"""
    anchor, _, limit, direction, fraction, real = batch(bank, draw)
    perm = exchange_within_stage(bank.y[draw.ref])
    u = ((real[:, :3] - anchor[:, :3]) / limit[:, :3]).clamp(-1, 1)
    observed = real[:, 3:] - anchor[:, 3:]
    linked = CORE_LINK_SHARE * limit[:, 3:] * core_step(u, direction, fraction)
    swapped = CORE_LINK_SHARE * limit[:, 3:] * core_step(u[perm], direction, fraction)
    rows = []
    for stage in original.MINORITY:
        ids = np.flatnonzero(bank.y[draw.ref] == stage)
        rows.append(dict(stage=int(stage), n=len(ids), anchor_rmse=rms(observed[ids]),
                         aligned_rmse=rms((observed-linked)[ids]), exchanged_rmse=rms((observed-swapped)[ids])))
    return rows


def generate(bank, draw, seed, serial):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = bank.x.shape[1]
    controls = bank.controls["nonlinear"].shape[1]
    model = ConditionalGenerator(width, controls, serial)
    force_critic = original.network(3 + controls, 1)
    joint_critic = original.network(width + controls, 1)
    critics = nn.ModuleList([force_critic, joint_critic])
    go = torch.optim.Adam(model.parameters(), lr=.0003, betas=(0., .9))
    co = torch.optim.Adam(critics.parameters(), lr=.0004, betas=(0., .9))
    scale = torch.as_tensor(bank.scale, dtype=torch.float32)
    for _ in range(original.STEPS):
        for _ in range(original.CRITICS):
            sampled = bank.plans["nonlinear"].draw((original.PER_STAGE, original.PER_STAGE), rng)
            anchor, c, limit, direction, fraction, real = batch(bank, sampled)
            with torch.no_grad():
                fake = model(anchor, c, limit, torch.randn(len(c), original.NOISE), direction, fraction)
            dloss = (original.critic_loss(force_critic, real[:, :3]*scale[:3], fake[:, :3]*scale[:3], c)
                     + original.critic_loss(joint_critic, real*scale, fake*scale, c)) / 2
            co.zero_grad(set_to_none=True)
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake = model(anchor, c, limit, torch.randn(len(c), original.NOISE), direction, fraction)
        adv = -(joint_critic(torch.cat((fake*scale, c), 1)).mean()
                + force_critic(torch.cat((fake[:, :3]*scale[:3], c), 1)).mean()) / 2
        reference_force = ((real[:, :3]-anchor[:, :3]) / limit[:, :3]).clamp(-1, 1)
        force_loss = F.smooth_l1_loss((fake[:, :3]-anchor[:, :3]) / limit[:, :3], reference_force)
        loss = (adv + .5 * original.moment_loss(fake*scale, real*scale)
                + .1 * ((fake-anchor)*scale).square().sum(1).mean() + FORCE_LOSS_WEIGHT * force_loss)
        go.zero_grad(set_to_none=True)
        loss.backward()
        go.step()
        critics.requires_grad_(True)

    assert torch.isfinite(dloss) and torch.isfinite(loss)
    with torch.no_grad():
        anchor, c, limit, direction, fraction, _ = batch(bank, draw)
        z = torch.randn(len(c), original.NOISE, generator=torch.Generator().manual_seed(seed + 719))
        args = (anchor, c, limit, z, direction, fraction)
        perm = exchange_within_stage(bank.y[draw.ref])
        fake = model(*args).numpy().astype(float)
        outputs = {"new_two" if serial else "new_single": fake}
        log = diagnostics(fake, anchor.numpy(), limit.numpy(), perm.numpy())
        if serial:
            swapped = model(*args, exchange=perm).numpy().astype(float)
            cut = model(*args, disconnect=True).numpy().astype(float)
            for alternative in (swapped, cut):
                np.testing.assert_array_equal(fake[:, :3], alternative[:, :3])
            outputs.update(exchange=swapped, cut=cut)
            log.update(exchanged_core_rms=rms(fake[:, 3:]-swapped[:, 3:]),
                       cut_core_rms=rms(fake[:, 3:]-cut[:, 3:]))
        else:
            # Algebraically, exchanging the actual first-stage outputs cannot change the parallel core.
            log["exchanged_core_rms"] = 0.0
        for values in outputs.values():
            assert np.isfinite(values).all()
            assert np.all(np.abs(values-anchor.numpy()) <= limit.numpy()+2e-5)
        log.update(generator_parameters=sum(p.numel() for p in model.parameters()),
                   critic_parameters=sum(p.numel() for p in critics.parameters()))
    return outputs, log
