"""Train and select checkpoints on the two source cutters before writing outer scores."""
import argparse
import os
import random
import time

from common import CACHE, ROOT, SETS, SEEDS, digest, dump, read, save, valid, waves
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

GRIDS={'Flore':(5,10,20,40,70,100,150),'DFD':(5,10,20,40,70,100,140)}
NORM={'Flore':'source_axes','DFD':'domain_standard'}

def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def run_fit(method, x, groups, labels, train, target, seed, epochs, cache):
    if valid(cache):
        with np.load(cache) as z:
            np.testing.assert_array_equal(target,z['ids'])
            assert all(f'score_{e}' in z for e in epochs)
        return
    reset(seed)
    t0=time.monotonic()
    if method=='Flore':
        from flore_model import fit
    else:
        from dfd_model import fit
    cache.parent.mkdir(parents=True,exist_ok=True)
    out=fit(x[train],labels.loc[train].to_numpy(dtype='int64'),groups[train],x[target],
            seed,epochs,cache.parent/cache.stem)
    assert set(epochs)==set(out)
    for z in out.values():
        assert z.shape==(len(target),3) and np.isfinite(z).all()
    save(cache,dict(ids=target,**{f'score_{e}':z for e,z in out.items()}),
         training_rows=len(train),sources=sorted(map(int,set(groups[train]))),
         test_rows=len(target),seed=seed,seconds=round(time.monotonic()-t0,1),epochs=epochs)
    print('Sealed',method,cache,round(time.monotonic()-t0,1),'s',flush=True)

def run(method,dataset,seeds,helds,inner_only=None):
    data=waves(dataset)
    bins=128 if method=='DFD' else 256
    # Nonoverlapping time cells use all 4,096 samples on all three axes.
    x=np.ascontiguousarray(data.reshape(len(data),3,bins,4096//bins).mean(-1,dtype=np.float64),dtype=np.float32)
    if method=='Flore':
        x=x.transpose(0,2,1).copy()
    else:
        x=x.reshape(len(x),-1)
    index=pd.read_csv(CACHE/f'{dataset}_index.csv',usecols=['signal_row','tool']).sort_values('signal_row')
    np.testing.assert_array_equal(index.signal_row,np.arange(len(x)))
    groups=index.tool.to_numpy()
    for held in helds:
        sources=sorted(set(SETS[dataset])-{held})
        visible=pd.read_csv(CACHE/f'{dataset}_source_{held}.csv').set_index('signal_row')
        labels=visible.stage_code
        train=np.flatnonzero(groups!=held)
        target=np.flatnonzero(groups==held)
        np.testing.assert_array_equal(labels.index,train)
        np.testing.assert_array_equal(groups[train],visible.tool)
        for seed in seeds:
            folder=ROOT/'unified'/method/dataset/f'held_{held}'/str(seed)
            files=[]
            directions=sources if inner_only is None else [inner_only]
            assert set(directions)<=set(sources)
            for donor in directions:
                tr=np.flatnonzero(groups==donor)
                test=np.flatnonzero((groups!=donor)&(groups!=held))
                file=folder/f'from_{donor}_{NORM[method]}.npz'
                if not valid(file):
                    if method=='Flore':
                        # Source-only learning can be shared. Both recipient cutters are scored
                        # separately in an evaluation-only forward pass after each checkpoint.
                        cached=ROOT/'source_only'/dataset/f'from_{donor}'/f'{seed}.npz'
                        all_test=np.flatnonzero(groups!=donor)
                        run_fit(method,x,groups,labels,tr,all_test,seed,GRIDS[method],cached)
                        with np.load(cached) as z:
                            ids=np.searchsorted(z['ids'],test)
                            np.testing.assert_array_equal(z['ids'][ids],test)
                            save(file,{k:z[k][ids] for k in z.files},source_only_sha256=digest(cached))
                    else:
                        run_fit(method,x,groups,labels,tr,test,seed,GRIDS[method],file)
                files.append(file)
            if inner_only is not None:
                continue
            scores=[]
            for ep in GRIDS[method]:
                folds=[]
                for file in files:
                    with np.load(file) as z:
                        pred=z[f'score_{ep}'].argmax(1)
                        folds.append(f1_score(labels.loc[z['ids']],pred,average='macro',labels=[0,1,2],zero_division=0))
                scores.append(float(np.mean(folds)))
            chosen=GRIDS[method][int(np.argmax(scores))]
            lock=dict(source=sources,normalization=NORM[method],head='score',selected_epoch=chosen,
                      grid=GRIDS[method],source_macro_f1=scores,validation_sha256=[digest(f) for f in files])
            dump(folder/'source_lock.json',lock)
            run_fit(method,x,groups,labels,train,target,seed,(chosen,),folder/'outer.npz')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['Flore','DFD'])
    p.add_argument('--dataset',nargs='+',default=['M2','PHM'])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--held',type=int,nargs='+')
    p.add_argument('--inner-only',type=int,help='Prepare just this labeled source direction for a scheduled fold.')
    a=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for ds in a.dataset:
            run(a.method,ds,a.seeds,a.held or SETS[ds],a.inner_only)
