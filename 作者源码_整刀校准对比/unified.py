"""Fit published backbones on the locked 3x4096 input; score outer targets without their labels."""
import argparse
import ast
import contextlib
import json
import math
import os
import random
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy import signal
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from threadpoolctl import threadpool_limits
from original_hi import ROOT, digest, dump, upstream
from original_cd import SCRIPT

CACHE=ROOT.parent/'跨刀磨损_近三年五法对比/input'
SETS={'PHM':(1,4,6),'M2':(4,5,6)}
SEEDS=(42,2026,3407)
EPOCHS={'Hi-MDTCN':(5,10,15,20,25,30),'CDAGAN':(10,20,40,60,80,100)}
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def common_views(name,method):
    manifest=json.loads((CACHE/f'{name}_manifest.json').read_text(encoding='utf8'))
    assert digest(manifest['force_path'])==manifest['waves_sha']
    waves=np.load(manifest['force_path'],mmap_mode='r')
    assert waves.shape[1:]==(3,4096) and manifest['rate']==25000
    if method=='Hi-MDTCN':
        b,a=signal.butter(4,1600,fs=25000)
        x=np.empty_like(waves)
        for i in range(0,len(x),48):
            x[i:i+48]=signal.filtfilt(b,a,waves[i:i+48],axis=-1)
    else:
        # Three axes share the original 512 input positions. Keep signed DC on each axis
        # and the maximum amplitude in consecutive, nonoverlapping bands of the entire FFT.
        x=np.empty((len(waves),512),dtype=np.float32)
        for i in range(0,len(x),48):
            v=waves[i:i+48]
            amp=np.abs(np.fft.rfft(v))/4096
            cols=[]
            for axis,nb in enumerate((170,170,169)):
                cols.append(v[:,axis].mean(-1,keepdims=True))
                cols.append(np.stack([s.max(1) for s in np.array_split(amp[:,axis,1:],nb,axis=1)],axis=1))
            x[i:i+len(v)]=np.concatenate(cols,axis=1)
    return x,manifest['waves_sha']

def selected_architecture():
    # Import the original network and loss definitions without triggering its experiment.
    tree=ast.parse(SCRIPT.read_text(encoding='utf8'))
    wanted={'selfattention','Generator','Discriminator','weights_init','compute_covariance','coral'}
    body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
    assert {n.name for n in body}==wanted
    scope=dict(torch=torch,nn=nn,F=F,spectral_norm=spectral_norm,n_classes=3,TASKNUM=3,latent_dim=100)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(SCRIPT),'exec'),scope)
    return scope

def tensor(v):
    return torch.as_tensor(np.ascontiguousarray(v),device=DEVICE)

def hi_fit(x,y,domain,t,seed,epochs,normalization,state_dir=None):
    m=upstream(6)
    # One training-only scale per axis retains the signed load differences of this protocol.
    mean=x.mean((0,2),dtype=np.float64).astype('f')
    scale=x.std((0,2),dtype=np.float64).astype('f').clip(1.e-6)
    def pack(a):
        if normalization=='per_cut':
            a=(a-a.mean(-1,keepdims=True))/(a.std(-1,keepdims=True)+1.e-8)
        else:
            a=(a-mean[None,:,None])/scale[None,:,None]
        a=np.pad(a,((0,0),(0,0),(0,4))).reshape(-1,3,50,82).transpose(0,2,1,3)
        return tensor(a)
    def expand(a):
        return F.pad(a,(0,0,0,4)).contiguous()
    train,target,lab=pack(x),pack(t),tensor(y)
    net=m.HierarchicalTCNClassifier().to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5)
    result={}
    def infer():
        net.eval()
        with torch.inference_mode():
            return torch.cat([net(expand(a)) for a in target.split(32)]).cpu().numpy()
    if state_dir and (state_dir/'weights.json').is_file():
        hashes=json.loads((state_dir/'weights.json').read_text())
        for ep in epochs:
            file=state_dir/f'epoch_{ep}.pt'
            assert digest(file)==hashes[str(ep)]
            net.load_state_dict(torch.load(file,map_location=DEVICE,weights_only=True))
            result[ep]=infer()
        return result
    hashes={}
    if state_dir:
        state_dir.mkdir(exist_ok=True,parents=True)
    for ep in range(1,max(epochs)+1):
        net.train()
        total=0.
        for ix in torch.randperm(len(train),device=DEVICE).split(20):
            logits=net(expand(train[ix]))
            loss=F.cross_entropy(logits,lab[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(ix)
        # No anonymous target labels in learning rate control.
        scheduler.step(total/len(train))
        if ep in epochs:
            result[ep]=infer()
            if state_dir:
                file=state_dir/f'epoch_{ep}.pt'
                torch.save(net.state_dict(),file)
                hashes[str(ep)]=digest(file)
    if state_dir:
        dump(state_dir/'weights.json',hashes)
    return result

def sample_order(ids,length,rng):
    return np.concatenate([rng.permutation(ids) for _ in range(math.ceil(length/len(ids)))])[:length]

def cd_fit(x,y,domain,t,seed,epochs,normalization):
    scope=selected_architecture()
    scale=x.max(0)-x.min(0)
    scale[scale<1.e-12]=1.
    lo=x.min(0)
    xt=tensor(np.clip((x-lo)/scale,0,1)[:,None,:])
    target=tensor(np.clip((t-lo)/scale,0,1)[:,None,:])
    lab=tensor(y)
    rng=np.random.default_rng(seed)
    if len(np.unique(domain))==2:
        streams=[np.flatnonzero(domain==s) for s in np.unique(domain)]
    else:
        # The native discriminator has three domain heads. An inner fold has only one
        # labeled cutter, so partition its rows into two disjoint, stratified streams.
        shuffled=[rng.permutation(np.flatnonzero(y==c)) for c in range(3)]
        streams=[np.concatenate([v[j::2] for v in shuffled]) for j in range(2)]
    assert not len(np.intersect1d(*streams)) and sum(map(len,streams))==len(y)
    g,d=scope['Generator'](1).to(DEVICE),scope['Discriminator'](1).to(DEVICE)
    g.apply(scope['weights_init'])
    d.apply(scope['weights_init'])
    og=torch.optim.Adam(g.parameters(),lr=.001,betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=.001,betas=(.5,.999))
    b=64
    steps=math.ceil(max(map(len,streams))/b)
    total=steps*b
    tags=torch.arange(3,device=DEVICE).repeat_interleave(b)
    ones=torch.ones((3*b,1),device=DEVICE)
    zeros=torch.zeros_like(ones)
    result={}
    for ep in range(1,max(epochs)+1):
        d.train()
        g.train()
        orders=[sample_order(ids,total,rng).reshape(steps,b) for ids in (*streams,np.arange(len(t)))]
        if (ep-1)%8==0:
            noise=tensor(rng.normal(size=(b,100)).astype('f'))
            generated_label=tensor(rng.integers(0,3,size=b,dtype=np.int64))
        repeated=generated_label.repeat(3)
        for ix,jx,kx in zip(*orders):
            real=[xt[ix],xt[jx],target[kx]]
            ysrc=torch.cat((lab[ix],lab[jx]))
            og.zero_grad(set_to_none=True)
            generated=g(noise,generated_label,tags)
            adv,_,cls=d([generated[:,i:i+1] for i in range(3)])
            lg=(F.binary_cross_entropy(torch.cat(adv),ones)+F.cross_entropy(torch.cat(cls),repeated))/2
            lg.backward()
            og.step()
            od.zero_grad(set_to_none=True)
            with torch.no_grad():
                generated=g(noise,generated_label,tags)
            adv,_,cls=d(real)
            real_loss=(F.binary_cross_entropy(torch.cat(adv),ones)+F.cross_entropy(torch.cat(cls[:2]),ysrc))/2
            adv,_,cls=d([generated[:,i:i+1] for i in range(3)])
            fake_loss=(F.binary_cross_entropy(torch.cat(adv),zeros)+F.cross_entropy(torch.cat(cls),repeated))/2
            # The package computes CORAL after its fake forward, on the generated domain embeddings.
            feats=[a.reshape(a.shape[0]*a.shape[1],-1) for a in d.x1]
            align=sum(scope['coral'](feats[i],feats[j]) for i,j in ((0,1),(0,2),(1,2)))/3
            loss=(real_loss+fake_loss)/2+1000*align
            loss.backward()
            od.step()
        if ep in epochs:
            d.eval()
            with torch.inference_mode():
                # Also expose the two supervised input maps for a source-only choice of readout.
                scores=torch.cat([torch.stack(d([a,a,a])[2],dim=1) for a in target.split(24)])
                for name,p in [('target_head',scores[:,2]),('source_heads',scores[:,:2].mean(1)),
                               ('all_heads',scores.mean(1))]:
                    result[name,ep]=p.clamp_min(1.e-12).log().cpu().numpy()
    return result

def train_one(fun,view,train,ids,seed,epochs,base,normalization):
    y=train.stage_code.to_numpy(dtype=np.int64)
    train_ids=train.signal_row.to_numpy()
    assert not np.intersect1d(train_ids,ids).size
    if base.with_suffix('.json').exists():
        meta=json.loads(base.with_suffix('.json').read_text())
        assert digest(base.with_suffix('.npz'))==meta['sha256'] and list(epochs)==meta['epochs'] and meta['code']==digest(__file__)
        return
    reset(seed)
    # Randomize rows on both sides; row identifiers only restore output order.
    rng=np.random.default_rng(seed+8791)
    it=rng.permutation(len(train))
    jt=rng.permutation(len(ids))
    options={}
    if fun is hi_fit and train.tool.nunique()==1:
        import hashlib
        # Reuse only a single-donor supervised trajectory with identical source rows,
        # labels and waveforms. Validation targets never affect BN, SGD, or the LR schedule.
        sig=hashlib.sha256()
        for v in (train_ids,y,view[train_ids]):
            sig.update(np.ascontiguousarray(v).tobytes())
        sig.update((digest(__file__)+normalization+str(seed)).encode())
        options['state_dir']=ROOT/'single_source_weights'/sig.hexdigest()
    pred=fun(view[train_ids[it]],y[it],train.tool.to_numpy()[it],view[ids[jt]],seed,epochs,normalization,**options)
    restore=np.argsort(jt)
    if fun is hi_fit:
        pred={(normalization,ep):v for ep,v in pred.items()}
    assert set(e for _,e in pred)==set(epochs) and all(np.isfinite(v).all() and v.shape==(len(ids),3) for v in pred.values())
    temp=base.with_suffix('.tmp.npz')
    np.savez_compressed(temp,ids=ids,**{n+'_'+str(e):v[restore] for (n,e),v in pred.items()})
    os.replace(temp,base.with_suffix('.npz'))
    dump(base.with_suffix('.json'),dict(sha256=digest(base.with_suffix('.npz')),epochs=list(epochs),
         seed=seed,train_ids_sha256=__import__('hashlib').sha256(train_ids.astype('<i8').tobytes()).hexdigest(),
         n_train=len(train),labeled_tools=sorted(map(int,train.tool.unique())),code=digest(__file__)))

def run(method,name,folds,seeds):
    view,wave_sha=common_views(name,method)
    fun=hi_fit if method=='Hi-MDTCN' else cd_fit
    index=pd.read_csv(CACHE/f'{name}_index.csv')
    for held in folds:
        src=pd.read_csv(CACHE/f'{name}_source_{held}.csv').sort_values('signal_row')
        test=index.loc[index.tool==held,'signal_row'].to_numpy()
        assert set(src.tool)==set(SETS[name])-{held}
        for seed in seeds:
            dest=ROOT/'unified'/method/name/f'held_{held}'/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            normalizations=['per_cut','source_scale'] if method=='Hi-MDTCN' else ['source_scale']
            heads=normalizations if method=='Hi-MDTCN' else ['target_head','source_heads','all_heads']
            grid=[(e,k) for e in EPOCHS[method] for k in heads]
            measurements=[]
            for donor in sorted(src.tool.unique()):
                train=src[src.tool==donor]
                other=src[src.tool!=donor]
                scores={}
                for norm in normalizations:
                    name_inner=dest/f'from_{donor}_{norm}'
                    train_one(fun,view,train,other.signal_row.to_numpy(),seed,EPOCHS[method],name_inner,norm)
                    with np.load(name_inner.with_suffix('.npz')) as f:
                        np.testing.assert_array_equal(f['ids'],other.signal_row)
                        y=other.stage_code.to_numpy()
                        for e,k in grid:
                            col=k+'_'+str(e)
                            if col in f:
                                p=f[col].argmax(1)
                                scores[e,k]=(float(np.mean(p==y)),float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)))
                measurements.append([scores[g] for g in grid])
            cv=np.mean(measurements,axis=0)
            best=max(range(len(cv)),key=lambda i:(cv[i,0],cv[i,1],-i))
            epoch,head=grid[best]
            norm=head if method=='Hi-MDTCN' else 'source_scale'
            dump(dest/'source_lock.json',dict(held=held,source=sorted(map(int,src.tool.unique())),
                 selected_epoch=epoch,head=head,normalization=norm,grid=grid,inner_acc_f1=measurements,seed=seed,
                 input_sha=wave_sha,method=method,trainer_sha=digest(__file__)))
            train_one(fun,view,src,test,seed,[epoch],dest/'outer',norm)
            print('Completed',method,name,held,seed,epoch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=list(EPOCHS))
    p.add_argument('dataset',choices=list(SETS))
    p.add_argument('--fold',type=int,action='append')
    p.add_argument('--seed',type=int,action='append')
    a=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(a.method,a.dataset,a.fold or SETS[a.dataset],a.seed or SEEDS)
