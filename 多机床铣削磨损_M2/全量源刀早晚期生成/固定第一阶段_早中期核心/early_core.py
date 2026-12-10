"""Source-only early/middle contrast and deterministic replay of the original force head."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

import wear_gan as gan


GUIDE_WEIGHT = 1.0
MAX_GAP = 2.0


class BinaryMargin:
    """Frozen differentiable copy of the source tool's early-positive RBF margin."""
    def __init__(self, cores, early, c, gamma):
        svm = SVC(C=c, gamma=gamma, class_weight="balanced").fit(cores,early)
        assert list(svm.classes_) == [False,True]
        self.support = torch.tensor(svm.support_vectors_,dtype=torch.float32)
        self.coef = torch.tensor(svm.dual_coef_[0],dtype=torch.float32)
        self.bias = float(svm.intercept_[0])
        self.gamma = gamma
        scores = self(torch.tensor(cores,dtype=torch.float32)).numpy()
        np.testing.assert_allclose(scores,svm.decision_function(cores),rtol=3e-5,atol=1e-4)

    def __call__(self, core):
        distance = (core[:,None,:]-self.support[None,:,:]).square().sum(2)
        return torch.exp(-self.gamma*distance) @ self.coef + self.bias


class StageGuide:
    def __init__(self, bank, svm_key):
        tools = np.unique(bank.tool)
        assert len(tools)==2
        cores = bank.x[:,3:]
        core_tensor = torch.tensor(cores,dtype=torch.float32)
        self.source_tool = bank.tool
        self.teachers = {}
        self.middle = np.full(len(cores),-1,dtype=int)
        self.middle_score = torch.zeros(len(cores))
        self.target_gap = torch.zeros(len(cores))
        self.audit = []
        for donor,ref_tool in (tools,tools[::-1]):
            train = (bank.tool==donor)&(bank.y<2)
            teacher = BinaryMargin(cores[train],bank.y[train]==0,svm_key[0],svm_key[1]/cores.shape[1])
            self.teachers[ref_tool] = teacher
            early = np.flatnonzero((bank.tool==ref_tool)&(bank.y==0))
            middle = np.flatnonzero((bank.tool==ref_tool)&(bank.y==1))
            dq = cdist(bank.q[early],bank.q[middle])
            cost = dq**2 + cdist(bank.x[early,:3],bank.x[middle,:3],metric="sqeuclidean")/3
            cost[dq>gan.Q_MATCH] = np.inf
            valid = np.isfinite(cost.min(1))
            reference = early[valid]
            comparison = middle[cost[valid].argmin(1)]
            self.middle[reference] = comparison
            scores = teacher(core_tensor).detach()
            self.middle_score[reference] = scores[comparison]
            self.target_gap[reference] = (scores[reference]-scores[comparison]).clamp(0,MAX_GAP)
            held = (bank.tool==ref_tool)&(bank.y<2)
            self.audit.append(dict(teacher=int(donor),reference_tool=int(ref_tool),early=int(len(early)),
                                   matched=int(len(reference)),positive=int((self.target_gap[reference]>0).sum()),
                                   source_validation_auc=float(roc_auc_score(bank.y[held]==0,scores[held]))))

    def margins(self, core, refs):
        # Only paired real-source early references whose stage ordering transfers receive supervision.
        margins, targets = [], []
        for tool,teacher in self.teachers.items():
            ids = np.flatnonzero((self.source_tool[refs]==tool)&(self.target_gap[refs].numpy()>0))
            if len(ids):
                rows = refs[ids]
                margins.append(teacher(core[ids])-self.middle_score[rows])
                targets.append(self.target_gap[rows])
        if not margins:
            return core.new_empty(0),core.new_empty(0)
        return torch.cat(margins),torch.cat(targets)

    def loss(self, core, refs):
        measured,target = self.margins(core,refs)
        return F.smooth_l1_loss(measured,target) if len(target) else core.new_zeros(())

    def assess(self, samples, draw):
        measured,target = self.margins(torch.tensor(samples[:,3:],dtype=torch.float32),draw.ref)
        return dict(supervised=int(len(target)), teacher_gap=float(measured.mean()),
                    margin_mae=float((measured-target).abs().mean()),
                    correctly_ordered=float((measured>0).float().mean()))


def fit(bank, draw, seed, force_history=None, guide=None, serial=True):
    """Replay baseline or train only the core against its saved per-update force outputs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim,c_dim = bank.x.shape[1],bank.controls["nonlinear"].shape[1]
    model = gan.Generator(dim,c_dim,serial)
    mean_critic = gan.network(3+c_dim,1)
    joint_critic = gan.network(dim+c_dim,1)
    critics = nn.ModuleList((mean_critic,joint_critic))
    frozen = force_history is not None
    assert frozen or (guide is None and serial)
    if frozen:
        model.mean.requires_grad_(False)
    go = torch.optim.Adam(model.core.parameters() if frozen else model.parameters(),lr=.0003,betas=(0.,.9))
    co = torch.optim.Adam(critics.parameters(),lr=.0004,betas=(0.,.9))
    scale = torch.tensor(bank.scale,dtype=torch.float32)
    history = []
    cursor = 0

    def forward(anchor,c,limit,z):
        nonlocal cursor
        if frozen:
            means = force_history[cursor]
            link = means if serial else anchor[:,:3] + limit[:,:3]*z[:,:3].tanh()
            inputs = torch.cat((anchor,c,z,link),dim=1)
            core = anchor[:,3:] + limit[:,3:]*model.core(inputs).tanh()
            fake = torch.cat((means,core),dim=1)
        else:
            fake = model(anchor,c,limit,z)
            history.append(fake[:,:3].detach().clone())
        cursor += 1
        return fake

    for _ in range(gan.STEPS):
        for _ in range(gan.CRITICS):
            sampled = bank.plans["nonlinear"].draw((gan.PER_STAGE,gan.PER_STAGE),rng)
            a,c,limit,real = bank.tensors(sampled,"nonlinear")
            with torch.no_grad():
                fake = forward(a,c,limit,torch.randn(len(c),gan.NOISE))
            dloss = (gan.critic_loss(mean_critic,real[:,:3]*scale[:3],fake[:,:3]*scale[:3],c)
                     +gan.critic_loss(joint_critic,real*scale,fake*scale,c))/2
            co.zero_grad(set_to_none=True)
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake = forward(a,c,limit,torch.randn(len(c),gan.NOISE))
        adv = -(joint_critic(torch.cat((fake*scale,c),1)).mean()
                +mean_critic(torch.cat((fake[:,:3]*scale[:3],c),1)).mean())/2
        loss = adv + .5*gan.moment_loss(fake*scale,real*scale) + .1*((fake-a)*scale).square().sum(1).mean()
        if guide is not None:
            loss = loss + GUIDE_WEIGHT*guide.loss(fake[:,3:],sampled.ref)
        go.zero_grad(set_to_none=True)
        loss.backward()
        go.step()
        critics.requires_grad_(True)
    assert torch.isfinite(loss) and torch.isfinite(dloss)
    with torch.no_grad():
        a,c,limit,_ = bank.tensors(draw,"nonlinear")
        z = torch.randn(len(c),gan.NOISE,generator=torch.Generator().manual_seed(seed+719))
        fake = forward(a,c,limit,z).numpy().astype(float)
    assert cursor == gan.STEPS*(1+gan.CRITICS)+1
    if frozen:
        assert len(force_history)==cursor
        np.testing.assert_array_equal(fake[:,:3],force_history[-1].numpy())
    assert np.isfinite(fake).all() and np.all(np.abs(fake-a.numpy())<=limit.numpy()+2e-5)
    return fake,history
