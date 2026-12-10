"""Shao et al. FAADG and Huang et al. RAHAN, adapted to the common force input."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import WaveEncoder, Reverse, batches, coral, seed_all, tensors, records, infer


def lmmd(source,target,ys,pt):
    n=len(source)
    z=torch.cat([source,target])
    d=(z.square().sum(1)[:,None]+z.square().sum(1)[None,:]-2*z@z.T).clamp_min(0)
    bandwidth=(d.detach().sum()/(len(z)*(len(z)-1))).clamp_min(1e-5)
    kernel=sum(torch.exp(-d/(bandwidth*s)) for s in (.25,.5,1.,2.,4.))/5
    ws=F.one_hot(ys,3).float()
    wt=pt.detach()
    active=(ws.sum(0)>0) & (F.one_hot(wt.argmax(1),3).sum(0)>0)
    ws=ws/ws.sum(0,keepdim=True).clamp_min(1)
    wt=wt/wt.sum(0,keepdim=True).clamp_min(1e-6)
    weights=torch.cat([ws,-wt])*active
    return (weights*(kernel@weights)).sum()/active.sum().clamp_min(1)


class Net(nn.Module):
    def __init__(self,uda):
        super().__init__()
        self.enc=WaveEncoder(uda)
        self.head=nn.Linear(48,3,bias=uda)
        self.adv=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Linear(32,2))
        self.uda=uda

    def logits(self,h):
        if self.uda:
            return self.head(h)
        return 12*F.linear(F.normalize(h),F.normalize(self.head.weight))


def fit(x,y,dom,t,seed,cfg,device):
    seed_all(seed)
    rng=np.random.default_rng(seed)
    x,t,y=tensors(x,t,y,'raw',device)
    uda=cfg['method']=='RAHAN'
    net=Net(uda).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'],eta_min=cfg['lr']*.05)
    history=[]
    for epoch in range(cfg['epochs']):
        p=epoch/max(cfg['epochs']-1,1)
        scale=2/(1+math.exp(-10*p))-1
        epoch_loss=[]
        for bundle in batches(dom,len(t),cfg['batch_per_source'],rng,uda):
            i,j=bundle[:2]
            ys=torch.cat([y[i],y[j]])
            if uda:
                # Balanced domain discriminator, independently of source/target batch sizes.
                h=net.enc(torch.cat([x[i],x[j],t[bundle[2]]]))
                hs,ht=h[:len(ys)],h[len(ys):]
                ds,dt=net.adv(Reverse.apply(h,scale)).split([len(hs),len(ht)])
                ld=(F.cross_entropy(ds,torch.zeros_like(ys))+
                    F.cross_entropy(dt,torch.ones(len(ht),device=device,dtype=torch.long)))/2
                loss=(F.cross_entropy(net.logits(hs),ys)+cfg['domain_loss']*ld+
                      cfg['lmmd_loss']*scale*lmmd(hs,ht,ys,net.logits(ht).softmax(1)))
            else:
                h=net.enc(torch.cat([x[i],x[j]]))
                a,b=h.chunk(2)
                domains=torch.cat([torch.zeros_like(y[i]),torch.ones_like(y[j])])
                ld=F.cross_entropy(net.adv(Reverse.apply(h,scale)),domains)
                beta=torch.as_tensor(rng.beta(cfg['beta_mix'],cfg['beta_mix'],(len(i),1)),
                                     dtype=h.dtype,device=device)
                mix=beta*a+(1-beta)*b
                labels=beta*F.one_hot(y[i],3)+(1-beta)*F.one_hot(y[j],3)
                logits=net.logits(mix)
                # A margin is subtracted from the logit of each endpoint label in its CE.
                ma=F.cross_entropy(logits-2.4*F.one_hot(y[i],3),y[i],reduction='none')
                mb=F.cross_entropy(logits-2.4*F.one_hot(y[j],3),y[j],reduction='none')
                margin=(beta[:,0]*ma+(1-beta[:,0])*mb).mean()
                loss=(F.cross_entropy(net.logits(h),ys)+cfg['domain_loss']*ld+
                      cfg['covariance_loss']*coral(a,b)+cfg['margin_loss']*margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss.append(loss.detach())
        scheduler.step()
        records(epoch_loss,history)
    net.eval()
    return infer(lambda v:net.logits(net.enc(v)).softmax(1),t),dict(epochs=cfg['epochs'],
           objective_history=history,trainable=sum(p.numel() for p in net.parameters()))
