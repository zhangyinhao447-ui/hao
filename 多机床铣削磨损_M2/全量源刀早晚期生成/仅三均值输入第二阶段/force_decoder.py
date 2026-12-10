"""Frozen-force WGAN readouts. The direct decoder only receives a (batch, 3) tensor."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

import wear_gan as gan


# A 3-55-70-30 decoder has exactly as many trainable parameters as the original 84-40-40-30 head.
ARMS = {"two": ("original", False), "res3": ("residual", False), "direct3": ("direct", False),
        "res3_wide": ("residual", True), "direct3_wide": ("direct", True)}


def make_decoder(reference, layout, wide, seed):
    if layout == "original":
        return reference.core
    with torch.random.fork_rng(devices=[]):
        if wide:
            torch.manual_seed(seed + 3241)
            head = nn.Sequential(nn.Linear(3,55), nn.LeakyReLU(.2), nn.Linear(55,70), nn.LeakyReLU(.2),
                                 nn.Linear(70,reference.core[-1].out_features))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        else:
            head = deepcopy(reference.core)
            first = nn.Linear(3,reference.core[0].out_features)
            with torch.no_grad():
                first.weight.copy_(reference.core[0].weight[:, -3:])
                first.bias.copy_(reference.core[0].bias)
            head[0] = first
    return head


def core_output(head, layout, force, anchor, condition, limit, noise):
    if layout == "direct":
        return head(force)
    if layout == "original":
        inputs = torch.cat((anchor,condition,noise,force),dim=1)
    else:
        inputs = force
    return anchor[:,3:] + limit[:,3:] * head(inputs).tanh()


def rms(x):
    a = np.asarray(x,dtype=np.float64)
    return float(np.sqrt(np.mean(a**2)))


def fit(bank, draw, seed, arm, force_history):
    layout,wide = ARMS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width,controls = bank.x.shape[1],bank.controls["nonlinear"].shape[1]
    reference = gan.Generator(width,controls,True)
    mean_critic = gan.network(3+controls,1)
    joint_critic = gan.network(width+controls,1)
    critics = nn.ModuleList((mean_critic,joint_critic))
    head = make_decoder(reference,layout,wide,seed)
    params = sum(p.numel() for p in head.parameters())
    assert params == (6270 if wide or layout=="original" else 3030)
    go = torch.optim.Adam(head.parameters(),lr=.0003,betas=(0.,.9))
    co = torch.optim.Adam(critics.parameters(),lr=.0004,betas=(0.,.9))
    scale = torch.tensor(bank.scale,dtype=torch.float32)
    tape = iter(force_history)

    def forward(a,c,limit):
        # Consume the same random draws as the baseline, including when only the first-stage output is used.
        z = torch.randn(len(c),gan.NOISE)
        means = next(tape)
        core = core_output(head,layout,means,a,c,limit,z)
        return torch.cat((means,core),dim=1)

    for _ in range(gan.STEPS):
        for _ in range(gan.CRITICS):
            sampled = bank.plans["nonlinear"].draw((gan.PER_STAGE,gan.PER_STAGE),rng)
            a,c,limit,real = bank.tensors(sampled,"nonlinear")
            with torch.no_grad():
                fake = forward(a,c,limit)
            dloss = (gan.critic_loss(mean_critic,real[:,:3]*scale[:3],fake[:,:3]*scale[:3],c)
                     + gan.critic_loss(joint_critic,real*scale,fake*scale,c))/2
            co.zero_grad(set_to_none=True)
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake = forward(a,c,limit)
        adv = -(joint_critic(torch.cat((fake*scale,c),1)).mean()
                + mean_critic(torch.cat((fake[:,:3]*scale[:3],c),1)).mean())/2
        loss = adv + .5*gan.moment_loss(fake*scale,real*scale) + .1*((fake-a)*scale).square().sum(1).mean()
        go.zero_grad(set_to_none=True)
        loss.backward()
        go.step()
        critics.requires_grad_(True)
    assert torch.isfinite(loss) and torch.isfinite(dloss)
    with torch.no_grad():
        a,c,limit,_ = bank.tensors(draw,"nonlinear")
        z = torch.randn(len(c),gan.NOISE,generator=torch.Generator().manual_seed(seed+719))
        force = next(tape)
        assert next(tape,None) is None
        perm = np.arange(len(force))
        for stage in gan.MINORITY:
            ids = np.flatnonzero(bank.y[draw.ref]==stage)
            perm[ids] = np.roll(ids,1)
        correction = force - a[:,:3]
        def decode(value):
            return core_output(head,layout,value,a,c,limit,z)
        normal = decode(force)
        zero = decode(a[:,:3])
        shuffled = decode(a[:,:3]+correction[perm])
        switched = decode(force[perm])
        if layout == "direct":
            torch.testing.assert_close(normal,core_output(head,layout,force,None,None,None,None),atol=0,rtol=0)
            torch.testing.assert_close(switched,normal[perm],atol=2e-6,rtol=1e-6)
        else:
            assert torch.all((normal-a[:,3:]).abs() <= limit[:,3:]+2e-5)
        sample = torch.cat((force,normal),dim=1).numpy().astype(float)
        without_correction = torch.cat((force,zero),dim=1).numpy().astype(float)
        assert np.isfinite(sample).all() and np.isfinite(without_correction).all()
        log = dict(parameters=params,force_rms=rms(correction),core_from_anchor_rms=rms(normal-a[:,3:]),
                   swap_correction_core_rms=rms(normal-shuffled),zero_correction_core_rms=rms(normal-zero),
                   swap_full_force_core_rms=rms(normal-switched))
    return sample,without_correction,log,head
