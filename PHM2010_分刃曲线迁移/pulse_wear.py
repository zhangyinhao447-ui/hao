"""Permutation-invariant soft sensor, trained with measured source flank widths and spline evidence."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import curve_evidence as ce
from wear_calibration import trajectory


class PulseSensor(nn.Module):
    def __init__(self):
        super().__init__()
        self.shape=nn.Sequential(nn.Conv1d(6,8,7,padding=3),nn.SiLU(),nn.AvgPool1d(3),
            nn.Conv1d(8,8,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten())
        self.edge=nn.Sequential(nn.Linear(32+12,24),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x):
        n=len(x);a=x.reshape(n*3,6,48);v=torch.cat((self.shape(a),a.mean(-1),a.std(-1)),dim=1)
        e=self.edge(v).reshape(n,3,-1);shared=e.mean(1,keepdim=True).expand_as(e)
        return F.softplus(self.predict(torch.cat((e,shared),dim=2))[:,:,0])+.05


def basis(n):
    q,b,i,j,r,_=ce.geometry(n)
    return tuple(torch.tensor(v,dtype=t) for v,t in ((q,torch.float32),(b,torch.float32),(i,torch.long),(j,torch.long),(r,torch.float32)))


def bend(curve,basis):
    q,b,i,j,c=basis
    z=curve-q@(q.T@curve);z=z/torch.norm(z).clamp_min(1e-5);v=b.T@z
    a,d=v[i],v[j];s=(a*a+d*d-2*c*a*d)/(1-c*c)
    return (s-s.mean())/s.std().clamp_min(.015)


def normalized(xs,xt):
    all_source=np.concatenate(xs);flat=all_source.transpose(3,0,1,2,4).reshape(6,-1)
    lo,md,hi=np.quantile(flat[:,::8],[.1,.5,.9],axis=1)
    scale=np.maximum(hi-lo,1e-5)
    def apply(z):return torch.tensor(np.clip((z-md[:,None])/scale[:,None],-5,5),dtype=torch.float32)
    return [apply(s) for s in xs],apply(xt)


def fit(xs,xt,flutes,ht,seed=521):
    torch.manual_seed(seed);net=PulseSensor();optimizer=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.015)
    s,t=normalized(xs,xt);bs=basis(315);widths=[torch.tensor(np.sort(w,axis=1)/100.,dtype=torch.float32) for w in flutes]
    refs=[bend(w.mean(1),bs).detach() for w in widths];out={};series={}
    # One observation remains one cut; the two channels of replication are real disjoint sets of revolutions.
    for epoch in range(1,101):
        for d,(x,w) in enumerate(zip(s,widths)):
            pred=net(x[:,epoch%2]);m=pred.mean(1);y=w.mean(1)
            value=F.smooth_l1_loss(pred.sort(1).values,w,beta=.06)+F.smooth_l1_loss(m,y,beta=.04)
            delta=torch.zeros(())
            for lag in (12,32,64):
                delta+=F.smooth_l1_loss(m[lag:]-m[:-lag],y[lag:]-y[:-lag],beta=.035)/3
            shape=F.smooth_l1_loss(bend(m,bs),refs[d],beta=.5) if epoch>30 else torch.zeros(())
            # Consistency on the same anonymous target record is label-free and permutation invariant.
            u=torch.randperm(len(t))[:40];a=net(t[u,0]).sort(1).values;b=net(t[u,1]).sort(1).values
            consistent=F.smooth_l1_loss(a,b,beta=.025)
            obj=value+.65*delta+.10*shape+.20*consistent
            optimizer.zero_grad();obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);optimizer.step()
        if epoch in (30,65,100):
            net.eval()
            with torch.no_grad():
                pred=.5*(net(t[:,0]).sort(1).values+net(t[:,1]).sort(1).values);width=pred.numpy()
            curve=trajectory(width,ht);agg=ce.projection(curve);mean=ce.projection(curve.mean(1,keepdims=True))[:,0]
            out[f'{epoch}/mean']=ce.location(mean);out[f'{epoch}/flutes']=ce.location(.7*mean+.3*agg.mean(1))
            series[str(epoch)]=width;net.train()
    return out,series,net.state_dict()
