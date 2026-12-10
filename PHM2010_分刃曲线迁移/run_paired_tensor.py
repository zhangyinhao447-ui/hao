"""Preserve the mean branch, align repeatable force cores to the incumbent source coordinates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import paired_tensor as pair
import calibrate_decisions as old
from run_curve import HERE,PREVIOUS,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary
from transfer_fix import transport


def run(held):
    root=HERE/f'paired/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=sensor_summary(mu,orders)
    old_dir=ce.OLD/f'safe/force/C{held}';choice_path=ce.OLD/f'revised/force/C{held}/lock.json';choice=old.load(choice_path)['choice'];route=old.load(old_dir/'lock.json')['selected'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    feat=HERE/'features/paired_tensor.npy';state=HERE/'features/paired_tensor.json';assert old.load(state)['sha256']==prior.sha(feat)
    files=(Path(__file__),Path(pair.__file__),Path(old.__file__),choice_path,old_dir/'lock.json',state,PREVIOUS/f'results/C{held}/plan.npz');sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').exists():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    halves=np.load(feat,mmap_mode='r');tensor_obs=halves.mean(1);diff=halves[:,0]-halves[:,1];options=[(s,a) for a in (.25,.65,1.) for s in (.45,1.4)]
    def order(rows,secondary):return rows[exp.old.anonymous_order(mu[rows],secondary[rows])]
    def encode(table,ids,selection,is_outer=False):
        idx=table.signal_row.to_numpy();yt=table.stage_code.to_numpy();dt=table.tool.to_numpy()
        if is_outer and route=='boundary_calibrated':
            errors=np.asarray(old.load(ce.OLD/f'consensus/force/C{held}/source_lock.json')['signed_cv_errors']);x,v,ref,b,bias=old.backup(mu,tensor,orders,idx,ids,table,keys,rank,cfg,choice,errors)
        else:x,v,ref,b,bias=old.primary(mu,tensor,orders,idx,ids,table,keys,rank,cfg,choice,is_outer and route=='anchored')
        f=exp.tensors_for_fold(mu,tensor_obs,idx,ids,yt,dt,rank);basis={};pairs=[];weight=f.weights/f.weights.sum()
        for strength,amount in selection:
            if strength not in basis:
                a,t=pair.train(f,diff[np.r_[idx,ids]],yt,dt,strength);a=transport(a,t,ref,b,1.)
                # Both views describe the identical measured source records. Register
                # only on those pairs; the target cannot influence the rotation.
                left=a[:,3:];right=x[:,3:];m=weight@left;mx=weight@right
                u,_,vt=np.linalg.svd(((left-m)*weight[:,None]).T@(right-mx),full_matrices=False);rot=u@vt
                basis[strength]=((left-m)@rot+mx,(t[:,3:]-m)@rot+mx)
            s,t=basis[strength];xa=x.copy();va=v.copy();xa[:,3:]=(1-amount)*x[:,3:]+amount*s;va[:,3:]=(1-amount)*v[:,3:]+amount*t
            np.testing.assert_array_equal(xa[:,:3],x[:,:3]);np.testing.assert_array_equal(va[:,:3],v[:,:3]);pairs.append((xa,va))
        return x,v,ref,b,bias,pairs
    cv=[]
    for tool in np.unique(d):
        table=src[src.tool==tool];val=src[src.tool!=tool].set_index('signal_row');ids=order(val.index.to_numpy(),orders[:,:,-1,-1]);truth=val.loc[ids,'stage_code'].to_numpy();x,v,ref,b,bias,pairs=encode(table,ids,options)
        cv.append([100*np.mean(old.original(a,t,table.stage_code.to_numpy(),table.tool.to_numpy(),keys,cfg,bias)[1]==truth) for a,t in [(x,v),*pairs]])
    cv=np.stack(cv);u=.5*cv.min(0)+.5*cv.mean(0);best=int(np.argmax(u[1:]));setting=options[best]
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),rank=rank,keys=keys,selected=setting,source_accuracy=cv.tolist(),candidates=[(0.,0.),*options],signature=sig));print('Paired-view source lock',held,setting,cv[:,[0,best+1]].round(2).tolist(),flush=True)
    scrambled=np.random.default_rng(311).permutation(te);ids=order(scrambled,summary if route=='boundary_calibrated' else orders[:,:,-1,-1]);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te)
    x,v,ref,b,bias,pairs=encode(src,ids,[setting],True);a,t=pairs[0];h=ref['ht'];out=dict(test=te,h=h[restore],bounds=b,landmark=np.digitize(h,b)[restore]);checks={}
    replay=HERE/f'ordinal_guard/C{held}';receipt=old.load(replay/'receipt.json');assert prior.sha(old_dir/'pred.npz')==old.load(old_dir/'receipt.json')['sha256']
    def heads(seed,fake=None,original_fake=None):
        with np.load(old_dir/'pred.npz') as archived:
            p=old.original(x,v,y,d,keys,cfg,bias,original_fake)[1];np.testing.assert_array_equal(p[restore],archived[f'full_{seed}'])
        out[f'svm_{seed}']=p[restore];out[f'full_{seed}']=old.original(a,t,y,d,keys,cfg,bias,fake)[1][restore];checks[str(seed)]=int((out[f'svm_{seed}']!=out[f'full_{seed}']).sum())
    heads('real');banks=prior.banks_for(src,a,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):np.testing.assert_array_equal(np.concatenate([g[k] for g in banks[1]]),plan[k])
    for seed in SEEDS:
        anchor,core,spec,step,log=prior.head.train_source_generation(a,y,keys,*banks,seed);filename=f'features_{seed}.npz';assert prior.sha(replay/filename)==receipt['outputs'][filename]
        with np.load(replay/filename) as f:heads(seed,(anchor,core),(f['anchor'],f['core']))
        np.savez_compressed(root/filename,anchor=anchor,core=core,spectrum=spec,step=step);prior.dump(root/f'train_{seed}.json',log);print('Matched late features',held,seed,len(core),flush=True)
    prior.dump(root/'trace.json',dict(bounds=b.tolist(),changed_vs_reproduced_original=checks,mean_coordinates_identical=True));np.savez_compressed(root/'pred.npz',**out)
    outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]];prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
