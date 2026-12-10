"""Cai et al., Sensors 2025, equations (1)-(11), three-force-channel adaptation."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import seed_all, tensors, batches, records, infer


class Encoder(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.norm1=nn.LayerNorm(d)
        self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Dropout(.1),nn.Linear(4*d,d))
        self.drop=nn.Dropout(.1)

    def forward(self,x,tau,delta):
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        weights=((tau*(q@k.transpose(1,2))+delta)/math.sqrt(x.size(-1))).softmax(-1)
        x=self.norm1(x+self.drop(self.out(weights@v)))
        return self.norm2(x+self.drop(self.ff(x)))


class MultiSource(nn.Module):
    def __init__(self,d=33,length=12):
        super().__init__()
        def projector(n):
            return nn.Sequential(nn.Linear(d*(length+1),64),nn.ReLU(),nn.Linear(64,n))
        self.tau=projector(1)
        self.delta=projector(length)
        self.blocks=nn.ModuleList([Encoder(d),Encoder(d)])
        self.adapt=nn.ModuleList([nn.Sequential(nn.Linear(length*d,128),nn.PReLU(),
                  nn.Linear(128,64),nn.PReLU(),nn.Linear(64,32),nn.PReLU()) for _ in range(2)])
        self.clf=nn.ModuleList([nn.Linear(32,3) for _ in range(2)])

    def encode(self,x):
        avg=x.mean(1,keepdim=True)
        sd=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5)
        tau=self.tau(torch.cat([x.flatten(1),sd[:,0]],1)).clamp(-5,5).exp()[:,:,None]
        delta=self.delta(torch.cat([x.flatten(1),avg[:,0]],1))[:,None,:]
        h=(x-avg)/sd
        for layer in self.blocks:
            h=layer(h,tau,delta)
        return (sd*(h+avg)).flatten(1)

    def predict(self,x):
        f=self.encode(x)
        return sum(head(a(f)).softmax(1) for a,head in zip(self.adapt,self.clf))/2


def fit(x,y,dom,t,seed,cfg,device):
    seed_all(seed)
    rng=np.random.default_rng(seed)
    x,t,y=tensors(x,t,y,'seq',device)
    net=MultiSource().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    history=[]
    for ep in range(cfg['epochs']):
        warm=cfg['warmup_epochs']
        factor=(ep+1)/warm if ep<warm else .5*(1+math.cos(math.pi*(ep-warm)/(cfg['epochs']-warm)))
        for g in opt.param_groups:
            g['lr']=cfg['lr']*factor
        coeff=1.8/(1+math.exp(-10*ep/(cfg['epochs']-1)))-1
        epoch_loss=[]
        for i,j,k in batches(dom,len(t),cfg['batch_per_source'],rng):
            fs=net.encode(torch.cat([x[i],x[j],t[k]])).chunk(3)
            ce=[]; sw=[]; pt=[]
            for idx,labels in enumerate((y[i],y[j])):
                a,b=net.adapt[idx](torch.cat([fs[idx],fs[2]])).chunk(2)
                ce.append(F.cross_entropy(net.clf[idx](a),labels))
                proj=F.normalize(torch.randn(32,cfg['projections'],device=device),dim=0)
                pa=(a@proj).sort(dim=0)[0]
                pb=(b@proj).sort(dim=0)[0]
                sw.append((pa-pb).abs().mean())
                pt.append(net.clf[idx](b).softmax(1))
            loss=sum(ce)/2+coeff*(sum(sw)/2+(pt[0]-pt[1]).abs().mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10.)
            opt.step()
            epoch_loss.append(loss.detach())
        records(epoch_loss,history)
    net.eval()
    return infer(net.predict,t),dict(epochs=cfg['epochs'],objective_history=history,
           trainable=sum(p.numel() for p in net.parameters()))
