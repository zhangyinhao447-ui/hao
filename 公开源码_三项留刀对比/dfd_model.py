"""Run DFD native modules, native learn()/loss/Sinkhorn/MDS and label-free inference."""
import ast
import contextlib
import importlib.util
import io
import json
import os
import pickle
import time
import warnings
from types import SimpleNamespace
from common import upstream
import numpy as np
import torch
from torch import nn,optim
from torch.nn import functional as F
from geomloss import SamplesLoss
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def network():
    mods=module(upstream('DFD','DFD/model/modules.py'),'dfd_nets')
    schedule=module(upstream('DFD','DFD/model/lr_scheduler.py'),'dfd_schedule')
    path=upstream('DFD','DFD/model/model.py')
    tree=ast.parse(path.read_text('utf8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.Assign))]
    scope={k:v for k,v in vars(mods).items() if not k.startswith('_')}
    scope.update(torch=torch,np=np,nn=nn,optim=optim,F=F,os=os,json=json,pickle=pickle,MDS=MDS,
                 SamplesLoss=SamplesLoss,TransformerLRScheduler=schedule.TransformerLRScheduler)
    exec(compile(ast.Module(nodes,[]),str(path),'exec'),scope)
    return scope['DFD']

def fit(x,y,domains,target,seed,epochs,logs):
    opt=module(upstream('DFD','DFD/configs/load0-load500.py'),'dfd_config').opt
    src=sorted(set(domains))
    opt.device='cuda' if torch.cuda.is_available() else 'cpu'
    opt.files=opt.all_domain_idx=list(range(len(src)+1))
    opt.src_domain_idx=list(range(len(src)))
    opt.tgt_domain_idx=[len(src)]
    opt.num_source,opt.num_target,opt.num_domain=len(src),1,len(src)+1
    opt.outf=str(logs)
    opt.input_dim=x.shape[1]
    opt.seed=seed
    warnings.filterwarnings('ignore',category=FutureWarning,module='sklearn.manifold')
    rng=np.random.default_rng(seed)
    net=network()(opt).to(opt.device)
    # Exactly as in dirg.load_domains(), scale coordinate-wise on this fit's
    # labeled sources and unlabeled recipient; never access recipient labels.
    scaler=StandardScaler().fit(np.concatenate([x,target]))
    tensors=[torch.as_tensor(scaler.transform(a),device=opt.device) for a in
             [*[x[domains==i] for i in src],target]]
    labels=[torch.as_tensor(a,device=opt.device) for a in
            [*[y[domains==i] for i in src],np.full(len(target),-1,dtype='int64')]]
    assert len(set(map(len,tensors)))==1
    n=len(target)
    def as_data(indices):
        return [(a[ix],b[ix],torch.full((len(ix),),i,device=opt.device,dtype=torch.long))
                for i,(a,b,ix) in enumerate(zip(tensors,labels,indices))]
    class Batches:
        def get_data(self):
            perm=[rng.permutation(n) for _ in tensors]
            for start in range(0,n-opt.batch_size+1,opt.batch_size):
                yield as_data([p[start:start+opt.batch_size] for p in perm])
    def infer(epoch):
        scores=[]
        net.eval()
        # Do not disturb the training RNG when checkpoints are evaluated.
        with torch.random.fork_rng(devices=[0] if opt.device=='cuda' else []):
            torch.manual_seed(seed+70001+epoch)
            with torch.no_grad():
                for start in range(0,n,128):
                    ix=np.arange(start,min(n,start+128))
                    net.__set_input__(as_data([ix]*len(tensors)))
                    net.__test_forward__()
                    scores.append(net.f_seq[-1].detach().cpu().numpy())
        return np.concatenate(scores)
    batches=Batches()
    result={}
    start=time.monotonic()
    with open(logs/'training.log','w',encoding='utf8') as log, contextlib.redirect_stdout(log):
        for ep in range(1,max(epochs)+1):
            net.learn(ep-1,batches)
            if net.nan_flag:
                raise FloatingPointError(f'DFD nonfinite loss at epoch {ep}')
            if ep in epochs:
                result[ep]=infer(ep)
            if ep in {1,5,10,20,40,70,100,140}:
                print('finished epoch',ep,'seconds',round(time.monotonic()-start,1),flush=True)
    return result
