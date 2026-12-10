"""Late-only direct sampling. Interpolation supplies a weak distributional training target."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from protocol import GAN, LATE_MODULE, network

BATCH, STEPS, NOISE = 32, 180, 8


def f32(x):
    return torch.as_tensor(x, dtype=torch.float32)


def adam(model, rate):
    return torch.optim.Adam(model.parameters(), lr=rate, betas=(0., .9))


def draw_noise(n, rng=None):
    q = 2 * torch.rand(n, 1, generator=rng) - 1
    nuisance = torch.randn(n, NOISE - 1, generator=rng)
    return torch.cat((q, nuisance), dim=1)


def order_noise(z, wear):
    order = torch.argsort(wear.flatten(), stable=True)
    return z[torch.argsort(z[:, 0], stable=True)][torch.argsort(order)]


class BankData:
    def __init__(self, bank, spectrum):
        self.bank, self.spectrum = bank, spectrum
        self.mean = f32(bank.x.mean(0))
        self.sd = f32(np.maximum(bank.x.std(0), .05))
        self.sm = f32(spectrum.mean(0))
        self.ss = f32(np.maximum(spectrum.std(0), .10))
        self.nc = bank.x.shape[1] - 3
        self.ns = spectrum.shape[1]
        self.scale = f32(bank.scale)
        self.local_scale = f32(np.r_[np.full(self.nc, self.nc**-.5), np.full(self.ns, self.ns**-.5)])
        t = (bank.time - bank.time[0]) / 60.
        rate = bank.beta[1] + 2 * bank.beta[2] * t
        c = np.column_stack((bank.q, (bank.curve(bank.time)-bank.wear_center)/bank.wear_sd,
                             np.log(np.maximum(rate, 1e-6))))
        self.cm = f32(c.mean(0))
        self.cs = f32(np.maximum(c.std(0), .05))
        self.coef = f32(bank.rcoef / bank.wear_sd)

    def batch(self, rng):
        b = self.bank
        ids = rng.integers(len(b.ends), size=BATCH)
        r = np.array([rng.choice(b.refs[i]) for i in ids])
        a, e = b.ends[ids].T
        frac = (b.time[r]-b.time[a])/(b.time[e]-b.time[a])
        x, c, alpha, _, _ = b.features(ids, frac, b.q[r])
        side = self.spectrum[a] + alpha[:,None] * (self.spectrum[e]-self.spectrum[a])
        return ((f32(b.x[r])-self.mean)/self.sd, (f32(x)-self.mean)/self.sd,
                (f32(self.spectrum[r])-self.sm)/self.ss, (f32(side)-self.sm)/self.ss, f32(c))

    def monotone(self, pair, c):
        score = ((pair * self.sd + self.mean) @ self.coef)
        delta = c[None,:,2] - c[:,None,2]
        valid = (delta >= 5./self.bank.wear_sd) & (torch.cdist(c[:,:2],c[:,:2]) <= 1.5)
        if not valid.any():
            return score.new_zeros(())
        return (.5*delta-(score[None,:]-score[:,None]))[valid].relu().mean()


def directions(width, seed):
    d = torch.randn(width, 16, generator=torch.Generator().manual_seed(seed))
    return F.normalize(d, dim=0) * width**.5


def interpolation_distance(fake, anchor, controls, projections):
    # Compare distributions in four equal-count progress strata, without assigning an
    # interpolated feature tuple as the pointwise label of a random noise realization.
    rows = torch.argsort(controls[:,2], stable=True).reshape(4,-1)
    f = torch.sort((fake @ projections)[rows], dim=1).values
    a = torch.sort((anchor @ projections)[rows], dim=1).values
    return (f-a).square().mean()


class PairNet(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.force = network(NOISE, 3)
        self.core = network(3+NOISE, nc)

    def forward(self, z, local):
        mu = self.force(z)
        return torch.cat((mu, self.core(torch.cat((mu,local),dim=1))), dim=1)


def warm(data, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PairNet(data.nc)
    width = data.nc+3
    critics = nn.ModuleList((network(7,1), network(width+4,1)))
    go, co = adam(net,.0003), adam(critics,.0004)
    proj = directions(width,1891)
    def sample(c):
        return net(order_noise(draw_noise(BATCH), c[:,2]), torch.randn(BATCH,NOISE))
    def shared(x):
        return (x*data.sd+data.mean)*data.scale
    for _ in range(STEPS):
        for _ in range(2):
            real, anchor, _, _, c = data.batch(rng)
            # This pass of the archived GAN sees raw condition coordinates and the
            # shared fold features multiplied only by each feature group's scale.
            cond = c
            with torch.no_grad():
                fake = shared(sample(c))
            y = shared(real)
            dl = .5*(GAN.critic_loss(critics[0],y[:,:3],fake[:,:3],cond)
                    +GAN.critic_loss(critics[1],y,fake,cond))
            co.zero_grad()
            dl.backward()
            co.step()
        critics.requires_grad_(False)
        pair = sample(c)
        fake = shared(pair)
        adv = -.5*(critics[0](torch.cat((fake[:,:3],cond),1)).mean()
                  +critics[1](torch.cat((fake,cond),1)).mean())
        loss = (adv + .5*LATE_MODULE.moment_term(fake,y)
                + .1*interpolation_distance(fake,shared(anchor),c,proj) + .5*data.monotone(pair,c))
        go.zero_grad()
        loss.backward()
        go.step()
        critics.requires_grad_(True)
    assert torch.isfinite(loss) and torch.isfinite(dl)
    return net.eval(), float(loss.detach())


def conditional(net, mu, z):
    return net(torch.cat((mu,z),dim=1))


def rms(x):
    return (x.square().mean(1)+1e-8).sqrt()


def final_head(data, seed):
    # As in the reference head, train against pairs with observed force; at synthesis
    # the exact same input slot receives G1's force. Never pass an endpoint or a core.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nc, ns = data.nc, data.ns
    net, critic = network(3+NOISE,nc+ns), network(nc+ns+7,1)
    go, co = adam(net,.0003), adam(critic,.0004)
    scale = data.local_scale
    proj = directions(nc+ns,1921)
    for _ in range(STEPS):
        for _ in range(2):
            real, anchor, side, side_anchor, c = data.batch(rng)
            mu = real[:,:3]
            cond = torch.cat(((c-data.cm)/data.cs,mu),dim=1)
            observed = torch.cat((real[:,3:],side),dim=1)
            with torch.no_grad():
                fake = conditional(net,mu,torch.randn(BATCH,NOISE))
            dl = GAN.critic_loss(critic,observed*scale,fake*scale,cond)
            co.zero_grad()
            dl.backward()
            co.step()
        critic.requires_grad_(False)
        a = conditional(net,mu,torch.randn(BATCH,NOISE))
        b = conditional(net,mu,torch.randn(BATCH,NOISE))
        avg = (a+b)*.5
        adv = -critic(torch.cat((a*scale,cond),dim=1)).mean()
        paired = F.smooth_l1_loss(avg[:,:nc],observed[:,:nc])+F.smooth_l1_loss(avg[:,nc:],observed[:,nc:])
        energy = (.5*(rms((a-observed)*scale)+rms((b-observed)*scale)-rms((a-b)*scale))).mean()
        joint = lambda p: torch.cat((mu/3**.5,p*scale),dim=1)
        anchor_local = torch.cat((anchor[:,3:],side_anchor),dim=1)
        loss = (adv+3*paired+2*energy+.1*LATE_MODULE.moment_term(joint(a),joint(observed))
                +.1*interpolation_distance(a*scale,anchor_local*scale,c,proj)
                +.5*data.monotone(torch.cat((mu,a[:,:nc]),dim=1),c))
        go.zero_grad()
        loss.backward()
        go.step()
        critic.requires_grad_(True)
    assert torch.isfinite(loss) and torch.isfinite(dl)
    return net.eval(), float(loss.detach())


def generate(bank, draw, spectrum, outer_seed):
    data = BankData(bank,spectrum)
    seed = outer_seed + 101*bank.tool
    first, loss1 = warm(data,seed)
    second, loss2 = final_head(data,seed)
    n = len(draw['wear'])
    gen = torch.Generator().manual_seed(seed+719)
    z, z0 = draw_noise(n,gen), torch.randn(n,NOISE,generator=gen)
    zc = torch.randn(n,NOISE,generator=torch.Generator().manual_seed(seed+8101))
    with torch.no_grad():
        provisional = first(z,z0)
        mu = provisional[:,:3]
        out = conditional(second,mu,zc)
        rng = np.random.default_rng(seed+891)
        perm = rng.permutation(n)
        alt = conditional(second,mu[perm],zc)
        noise_alt = conditional(second,mu,-zc)
        link = float((out[:,:data.nc]-alt[:,:data.nc]).square().mean().sqrt())
        noise = float((out[:,:data.nc]-noise_alt[:,:data.nc]).square().mean().sqrt())
        # Drawing all pairs requires noise only. Re-index the completed pairs to the
        # same sorted donor/progress slots for the unchanged boundary protection.
        ix = np.argsort(z[:,0].numpy(),kind='stable')[np.argsort(np.argsort(draw['wear'],kind='stable'),kind='stable')]
        base = (provisional*data.sd+data.mean).numpy()[ix].astype(float)
        core = (out[:,:data.nc]*data.sd[3:]+data.mean[3:]).numpy()[ix].astype(float)
        spec = (out[:,data.nc:]*data.ss+data.sm).numpy()[ix].astype(float)
        spec[:,:8] = np.clip(spec[:,:8],-3.5,3.5)
        zs = z.numpy()[ix]
    assert np.isfinite(base).all() and np.isfinite(core).all() and np.isfinite(spec).all()
    log = dict(donor=bank.tool, n=n, n_late_real=len(bank.x), core_dim=data.nc,
               warm_loss=loss1, head_loss=loss2, fixed_noise_force_shuffle_rms=link,
               fixed_force_noise_flip_rms=noise, raw_order=bank.order_stats(np.c_[base[:,:3],core],draw['cond']),
               warm_parameters=sum(p.numel() for p in first.parameters()),
               head_parameters=sum(p.numel() for p in second.parameters()))
    state = dict(first=first.state_dict(),second=second.state_dict(),mean=data.mean,sd=data.sd,
                 spectral_mean=data.sm,spectral_sd=data.ss)
    return base,core,spec,zs,z0.numpy()[ix],zc.numpy()[ix],log,state
