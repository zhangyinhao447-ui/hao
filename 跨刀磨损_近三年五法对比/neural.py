"""Deterministic batches and common tensor utilities for independent paper adaptations."""
import math
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize(x,t,kind):
    if kind=='fft':
        # A per-frequency log transform retains the DC amplitude in the frequency baseline.
        x=np.log1p(x)
        t=np.log1p(t)
        lo,hi=x.min(0),x.max(0)
        scale=np.maximum(hi-lo,1e-6)
        return ((x-lo)/scale).astype('f'),((t-lo)/scale).astype('f')
    axes=(0,1) if kind=='seq' else (0,2)
    a=np.asarray(x,dtype=float)
    mean=a.mean(axes,keepdims=True)
    sd=a.std(axes,keepdims=True)
    return ((x-mean)/np.maximum(sd,1e-6)).astype('f'),((t-mean)/np.maximum(sd,1e-6)).astype('f')


def tensors(x,t,y,view,device):
    x,t=normalize(x,t,view)
    return tuple(torch.as_tensor(a,device=device) for a in (x,t,y))


def batches(dom,n_target,batch,rng,with_target=True):
    groups=[np.flatnonzero(dom==i) for i in (0,1)]
    if with_target:
        groups.append(np.arange(n_target))
    steps=math.ceil(max(map(len,groups))/batch)
    # Every real file is included in each epoch. Only the tail is filled by resampling.
    streams=[]
    for g in groups:
        stream=np.concatenate([rng.permutation(g) for _ in range(math.ceil(steps*batch/len(g)))])
        streams.append(stream[:steps*batch].reshape(steps,batch))
    yield from zip(*streams)


def records(loss,history):
    total=torch.stack(loss).mean().detach().cpu().item()
    if not math.isfinite(total):
        raise FloatingPointError('Training loss became nonfinite')
    history.append(round(total,7))


def covariance(x):
    z=x-x.mean(0)
    return z.T@z/max(len(z)-1,1)


def coral(a,b):
    return (covariance(a)-covariance(b)).square().mean()/4


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):
        ctx.scale=scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx,dy):
        return -ctx.scale*dy,None


class AttentionResidual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(cin,cout,5,2,2,bias=False),nn.BatchNorm1d(cout),
                                nn.ReLU(),nn.Conv1d(cout,cout,3,1,1,bias=False),nn.BatchNorm1d(cout))
        self.skip=nn.Sequential(nn.Conv1d(cin,cout,1,2,bias=False),nn.BatchNorm1d(cout))
        self.gate=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(cout,max(4,cout//4),1),
                                nn.ReLU(),nn.Conv1d(max(4,cout//4),cout,1),nn.Sigmoid())

    def forward(self,x):
        y=self.conv(x)
        return F.relu(self.skip(x)+y*self.gate(y))


class WaveEncoder(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.front=nn.Sequential(nn.Conv1d(3,16,17,8,8,bias=False),nn.BatchNorm1d(16),nn.ReLU())
        if attention:
            self.blocks=nn.Sequential(AttentionResidual(16,24),AttentionResidual(24,32))
        else:
            self.blocks=nn.Sequential(nn.Conv1d(16,24,5,2,2),nn.BatchNorm1d(24),nn.ReLU(),
                                      nn.Conv1d(24,32,5,2,2),nn.BatchNorm1d(32),nn.ReLU())
        self.project=nn.Sequential(nn.Linear(32*4,48),nn.LayerNorm(48),nn.ReLU())

    def forward(self,x):
        h=self.blocks(self.front(x))
        return self.project(F.adaptive_avg_pool1d(h,4).flatten(1))


def infer(fn,t):
    with torch.no_grad():
        return torch.cat([fn(v) for v in t.split(128)]).cpu().numpy()
