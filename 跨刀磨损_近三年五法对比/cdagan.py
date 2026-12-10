"""He et al. attention/CORAL auxiliary-classifier GAN, adapted to the leave-cutter-out protocol."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from neural import seed_all, tensors, batches, coral, records


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label=nn.Embedding(3,64)
        self.domain=nn.Embedding(2,64)
        self.start=spectral_norm(nn.Linear(64,48*8))
        self.net=nn.Sequential(spectral_norm(nn.ConvTranspose1d(48,32,8,4,2)),
                 nn.BatchNorm1d(32),nn.ReLU(),spectral_norm(nn.ConvTranspose1d(32,16,8,4,2)),
                 nn.BatchNorm1d(16),nn.ReLU(),spectral_norm(nn.ConvTranspose1d(16,3,8,4,2)),nn.Sigmoid())

    def forward(self,z,y,domain):
        h=self.start(z*self.label(y)+self.domain(domain)).reshape(len(z),48,8)
        return self.net(F.relu(h))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # Domain-specific affine maps default to a common physical representation.
        self.scale=nn.Parameter(torch.ones(3,3,1))
        self.shift=nn.Parameter(torch.zeros(3,3,1))
        self.stem=nn.Sequential(nn.Conv1d(3,16,17,8,8),nn.LeakyReLU(.2))
        self.qkv=nn.Conv1d(16,24,1)
        self.attout=nn.Conv1d(8,16,1)
        self.gamma=nn.Parameter(torch.zeros(()))
        self.features=nn.Sequential(nn.Conv1d(16,24,5,2,2),nn.BatchNorm1d(24),nn.LeakyReLU(.2),
                    nn.Conv1d(24,32,5,2,2),nn.BatchNorm1d(32),nn.LeakyReLU(.2),nn.Flatten(),
                    nn.Linear(32*16,64),nn.LayerNorm(64),nn.LeakyReLU(.2))
        self.realfake=nn.Linear(64,1)
        self.wear=nn.Linear(64,3)

    def encode(self,x,d):
        v=self.stem(x*self.scale[d]+self.shift[d])
        q,k,val=self.qkv(v).chunk(3,1)
        att=(q.transpose(1,2)@k/8**.5).softmax(-1)
        return self.features(v+self.gamma*self.attout(val@att.transpose(1,2)))


def fit(x,y,dom,t,seed,cfg,device):
    seed_all(seed)
    rng=np.random.default_rng(seed)
    x,t,y=tensors(x,t,y,'fft',device)
    g=Generator().to(device)
    d=Discriminator().to(device)
    og=torch.optim.Adam(g.parameters(),lr=cfg['lr'],betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=cfg['lr'],betas=(.5,.999))
    b=cfg['batch_per_source']
    src_domains=torch.arange(2,device=device).repeat_interleave(b)
    target_dom=torch.full((b,),2,device=device,dtype=torch.long)
    lab_dom=torch.as_tensor(dom,device=device)
    hist_g=[]; hist_d=[]
    for ep in range(cfg['epochs']):
        losses_g=[]; losses_d=[]
        for i,j,k in batches(dom,len(t),b,rng):
            ys=torch.cat([y[i],y[j]])
            yr=torch.randint(3,(b,),device=device)
            dr=torch.randint(2,(b,),device=device)
            z=torch.randn(b,64,device=device)
            fake=g(z,yr,dr)
            real=torch.cat([x[i],x[j],t[k]])
            domains=torch.cat([src_domains,target_dom,dr])
            hs,ht,hf=d.encode(torch.cat([real,fake.detach()]),domains).split([2*b,b,b])
            h0,h1=hs.chunk(2)
            align=(coral(h0,h1)+coral(h0,ht)+coral(h1,ht))/3
            lh=F.softplus(-d.realfake(torch.cat([hs,ht]))).mean()+F.softplus(d.realfake(hf)).mean()
            ld=.5*lh+.5*(F.cross_entropy(d.wear(hs),ys)+F.cross_entropy(d.wear(hf),yr))+10*align
            od.zero_grad(set_to_none=True)
            ld.backward()
            od.step()
            for param in d.parameters():
                param.requires_grad_(False)
            d.eval()
            hf=d.encode(fake,dr)
            lg=(F.softplus(-d.realfake(hf)).mean()+F.cross_entropy(d.wear(hf),yr))/2
            og.zero_grad(set_to_none=True)
            lg.backward()
            og.step()
            for param in d.parameters():
                param.requires_grad_(True)
            d.train()
            losses_d.append(ld.detach())
            losses_g.append(lg.detach())
        records(losses_g,hist_g)
        records(losses_d,hist_d)
    g.eval()
    d.eval()
    n=(int((y==2).sum())+1)//2
    def embed(a,ds):
        return torch.cat([d.encode(i,j) for i,j in zip(a.split(128),ds.split(128))])
    with torch.no_grad():
        donor=torch.arange(n,device=device)%2
        late=torch.full((n,),2,device=device,dtype=torch.long)
        synth=g(torch.randn(n,64,device=device),late,donor)
        train=torch.cat([embed(x,lab_dom),embed(synth,donor)])
        labels=torch.cat([y,late])
        target=embed(t,torch.full((len(t),),2,device=device,dtype=torch.long))
    clf=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3)).to(device)
    opt=torch.optim.AdamW(clf.parameters(),lr=.002,weight_decay=.0001)
    hist_cls=[]
    for ep in range(cfg['classifier_epochs']):
        losses=[]
        for ix in torch.randperm(len(train),device=device).split(96):
            l=F.cross_entropy(clf(train[ix]),labels[ix])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            losses.append(l.detach())
        records(losses,hist_cls)
    clf.eval()
    with torch.no_grad():
        p=clf(target).softmax(1).cpu().numpy()
    return p,dict(epochs=cfg['epochs'],generator_objective=hist_g,discriminator_objective=hist_d,
           classifier_objective=hist_cls,synthetic_for_classifier=n,synthetic_stage='late',
           parameters_generator=sum(p.numel() for p in g.parameters()),parameters_discriminator=sum(p.numel() for p in d.parameters()))
