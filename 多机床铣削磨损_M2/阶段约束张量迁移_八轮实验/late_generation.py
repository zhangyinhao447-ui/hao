"""One-donor late-stage physical interpolation, paired conditional WGAN-GP, monotonic ablation."""
import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from shared_transfer import old

gan = old.gan
MIN_SPAN, Q_MAX, RUN_GAP = 5., 1.5, 40
BATCH = 32
STEPS = 180
SEEDS = (42, 2026, 3407)


def polynomial(t):
    return np.column_stack((np.ones_like(t), t, t**2))


def wear_estimator(x, wear):
    """Differentiable linear evaluation after fitting on real late records only."""
    def fit(rows):
        std = StandardScaler().fit(x[rows])
        ridge = Ridge(alpha=10., solver="svd").fit(std.transform(x[rows]), wear[rows])
        coef = ridge.coef_ / std.scale_
        return coef, ridge.intercept_ - std.mean_ @ coef
    ids = np.arange(len(x))
    held = np.empty(len(x))
    for block in np.array_split(ids, 4):
        coef, bias = fit(np.setdiff1d(ids, block))
        held[block] = x[block] @ coef + bias
    coef, bias = fit(ids)
    return coef, bias, dict(block_oof_spearman=float(spearmanr(held, wear).statistic),
                            block_oof_mae_um=float(np.abs(held-wear).mean()))


class LateBank:
    def __init__(self, x, meta, q):
        assert (meta.stage_code == 2).all() and meta.tool.nunique() == 1
        self.x = x
        self.tool = int(meta.tool.iloc[0])
        self.row = meta.signal_row.to_numpy(int)
        self.time = meta.cumulated_tool_contact_time.to_numpy(float)
        self.run = meta.run.to_numpy(int)
        self.wear = meta.wear.to_numpy(float)
        assert np.all(np.diff(self.time) > 0) and np.all(np.diff(self.run) > 0)
        self.q = gan.process_coordinates(q)
        minutes = (self.time - self.time[0]) / 60.
        design = polynomial(minutes)
        self.beta, _ = nnls(design, self.wear)
        # Descriptive interpolation check on published labels; these are not independent microscopy measurements.
        cv = {}
        for order in (2, 3):
            pred = np.empty(len(x))
            for block in np.array_split(np.arange(len(x)), 4):
                train = np.setdiff1d(np.arange(len(x)), block)
                coeff, _ = nnls(design[train, :order], self.wear[train])
                pred[block] = design[block, :order] @ coeff
            cv[str(order-1)] = float(np.abs(pred-self.wear).mean())
        self.rcoef, self.rbias, audit = wear_estimator(x, self.wear)
        self.wear_sd = max(self.wear.std(), 1.)
        self.wear_center = self.wear.mean()
        self.glimit = np.maximum(.5*x.std(0), 1e-4)
        self.scale = np.r_[np.full(3, 3**-.5), np.full(x.shape[1]-3, (x.shape[1]-3)**-.5)]
        fitted = self.curve(self.time)
        distance = cdist(self.q, self.q)
        allowed = ((self.run[None, :] > self.run[:, None]) &
                   (self.run[None, :] - self.run[:, None] <= RUN_GAP) &
                   (fitted[None, :] - fitted[:, None] >= MIN_SPAN) & (distance <= Q_MAX))
        ends, refs = [], []
        for a, b in zip(*np.nonzero(allowed)):
            ids = np.arange(a+1, b)
            frac = (self.time[ids] - self.time[a]) / (self.time[b]-self.time[a])
            valid = ids[(frac >= .2) & (frac <= .8) & (distance[a,ids] <= Q_MAX) & (distance[b,ids] <= Q_MAX)]
            if len(valid):
                ends.append((a,b))
                refs.append(valid)
        if not ends:
            raise ValueError(f"No eligible physically supported intervals on T{self.tool}")
        self.ends = np.asarray(ends)
        self.refs = refs
        self.details = dict(tool=self.tool, n_real_late=len(x), eligible_intervals=len(ends),
                            real_critic_reference_count=len(np.unique(np.concatenate(refs))), beta=self.beta.tolist(),
                            t_origin_seconds=float(self.time[0]), released_label_block_cv_mae=cv, **audit)

    def curve(self, time):
        return polynomial((np.asarray(time)-self.time[0])/60.) @ self.beta

    def features(self, intervals, frac, q=None):
        a, b = self.ends[intervals].T
        times = self.time[a] + frac*(self.time[b]-self.time[a])
        value = self.curve(times)
        alpha = (value-self.curve(self.time[a])) / (self.curve(self.time[b])-self.curve(self.time[a]))
        assert np.all((alpha > 0) & (alpha < 1))
        anchor = self.x[a] + alpha[:,None]*(self.x[b]-self.x[a])
        if q is None:
            q = self.q[a] + frac[:,None]*(self.q[b]-self.q[a])
        rate = self.beta[1] + 2*self.beta[2]*(times-self.time[0])/60.
        stdwear = (value-self.wear_center)/self.wear_sd
        condition = np.column_stack((q, stdwear, np.log(np.maximum(rate, 1e-6))))
        return anchor, condition, alpha, times, value

    def training_batch(self, rng):
        pick = rng.integers(len(self.ends), size=BATCH)
        r = np.array([rng.choice(self.refs[j]) for j in pick])
        a, b = self.ends[pick].T
        frac = (self.time[r]-self.time[a]) / (self.time[b]-self.time[a])
        anchor, condition, _, _, _ = self.features(pick, frac, self.q[r])
        return [torch.tensor(z,dtype=torch.float32) for z in (anchor, condition, self.x[r])]

    def draw(self, count, rng):
        ids = rng.choice(len(self.ends), size=count, replace=count > len(self.ends))
        frac = rng.uniform(.2, .8, size=count)
        anchor, cond, alpha, time, wear = self.features(ids, frac)
        a,b = self.ends[ids].T
        return dict(wear_x=anchor, time_x=self.x[a]+frac[:,None]*(self.x[b]-self.x[a]), cond=cond,
                    left=self.row[a], right=self.row[b], time=time, wear=wear, time_fraction=frac,
                    wear_fraction=alpha, donor=np.full(count,self.tool), interval_id=ids)

    def order_stats(self, values, cond):
        delta = cond[None,:,2] - cond[:,None,2]
        use = (delta >= MIN_SPAN/self.wear_sd) & (cdist(cond[:,:2], cond[:,:2]) <= Q_MAX)
        rv = (values @ self.rcoef+self.rbias-self.wear_center)/self.wear_sd
        change = rv[None,:]-rv[:,None]
        if not use.any():
            raise ValueError("No comparable late-order pairs")
        return dict(pairs=int(use.sum()), violations=int((change[use] <= 0).sum()),
                    hinge=float(np.maximum(.5*delta[use]-change[use],0).mean()))


class PairGenerator(nn.Module):
    def __init__(self, width, controls, serial):
        super().__init__()
        self.serial = serial
        self.global_head = gan.network(width+controls+gan.NOISE, 3)
        self.local_head = gan.network(3, width-3)
        for head in (self.global_head, self.local_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, anchor, cond, z, limit):
        h = torch.cat((anchor, cond, z), dim=1)
        mu = anchor[:,:3] + limit[:3]*self.global_head(h).tanh()
        link = mu if self.serial else anchor[:,:3]+limit[:3]*z[:,:3].tanh()
        core = anchor[:,3:] + limit[3:]*self.local_head(link).tanh()
        return torch.cat((mu,core), dim=1)


def moment_term(fake, real):
    fc = fake-fake.mean(0)
    rc = real-real.mean(0)
    cross = (fc[:,:3].T @ fc[:,3:] - rc[:,:3].T @ rc[:,3:])/len(fake)
    return ((fake.mean(0)-real.mean(0)).square().sum() +
            (fc.square().mean(0)-rc.square().mean(0)).abs().sum() + cross.square().sum())


def generate(bank, draw, seed, serial, monotone):
    local_seed = seed+101*bank.tool
    rng = np.random.default_rng(local_seed)
    torch.manual_seed(local_seed)
    dim, controls = bank.x.shape[1], draw["cond"].shape[1]
    model = PairGenerator(dim, controls, serial)
    critics = nn.ModuleList([gan.network(3+controls,1),gan.network(dim+controls,1)])
    go = torch.optim.Adam(model.parameters(), lr=.0003, betas=(0.,.9))
    co = torch.optim.Adam(critics.parameters(), lr=.0004, betas=(0.,.9))
    scale,limit = [torch.tensor(z,dtype=torch.float32) for z in (bank.scale,bank.glimit)]
    rcoef = torch.tensor(bank.rcoef/bank.wear_sd,dtype=torch.float32)
    mono_batches = 0
    for _ in range(STEPS):
        for _ in range(2):
            a,c,real = bank.training_batch(rng)
            with torch.no_grad():
                fake = model(a,c,torch.randn(len(a),gan.NOISE),limit)
            dloss = .5*(gan.critic_loss(critics[0],real[:,:3]*scale[:3],fake[:,:3]*scale[:3],c)
                        + gan.critic_loss(critics[1],real*scale,fake*scale,c))
            co.zero_grad()
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake = model(a,c,torch.randn(len(a),gan.NOISE),limit)
        adv = -.5*(critics[0](torch.cat((fake[:,:3]*scale[:3],c),1)).mean()
                   +critics[1](torch.cat((fake*scale,c),1)).mean())
        delta = c[None,:,2]-c[:,None,2]
        valid = (delta >= MIN_SPAN/bank.wear_sd) & (torch.cdist(c[:,:2],c[:,:2]) <= Q_MAX)
        score = fake @ rcoef
        mono = fake.new_zeros(())
        if valid.any():
            mono_batches += 1
            mono = (.5*delta-(score[None,:]-score[:,None]))[valid].relu().mean()
        loss = adv+.5*moment_term(fake*scale,real*scale)+.1*((fake-a)*scale).square().sum(1).mean()+monotone*mono
        go.zero_grad()
        loss.backward()
        go.step()
        critics.requires_grad_(True)
    assert mono_batches and torch.isfinite(loss) and torch.isfinite(dloss)
    with torch.no_grad():
        a,c = [torch.tensor(draw[k],dtype=torch.float32) for k in ("wear_x","cond")]
        z = torch.randn(len(a),gan.NOISE,generator=torch.Generator().manual_seed(local_seed+719))
        fake = model(a,c,z,limit)
        if serial:
            flat = a[:,3:]+limit[3:]*model.local_head(a[:,:3]).tanh()
            dependency = float((fake[:,3:]-flat).square().mean().sqrt())
        else:
            dependency = 0.
        values = fake.numpy().astype(float)
    assert np.isfinite(values).all() and np.all(np.abs(values-draw["wear_x"]) <= bank.glimit+2e-5)
    return values, dict(parameters=sum(p.numel() for p in model.parameters()), critic_parameters=sum(p.numel() for p in critics.parameters()),
                        steps=STEPS, critic_steps=2*STEPS, mono_active_batches=mono_batches, link_rms=dependency,
                        loss_final=float(loss.detach()), **bank.order_stats(values,draw["cond"]))
