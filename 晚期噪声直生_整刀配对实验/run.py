"""Train on two source tools, predict a complete anonymous held cutter, then seal predictions."""
import argparse
import ast
import os
from functools import lru_cache
from types import SimpleNamespace as NS

import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import generator
from protocol import Fold, HERE, LATE_MODULE, SEEDS, SETS, SPEC, atom_npz, digest, dump, margins, read


@lru_cache(maxsize=None)
def original_head(nc):
    # The archived M2 source script spells its 30 core coordinates as constants.
    # Substitute only these two dimensionalities for folds with a different locked rank.
    path = SPEC/'train.py'
    names = {'tensor','Triplets','normalized_output','rms_per_sample','update_generator','fit_head'}
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    tree.body = [n for n in tree.body if getattr(n,'name',None) in names]
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and type(n.value) is int and n.value in (30,33):
            n.value = nc if n.value==30 else nc+3
    env = dict(np=np,torch=torch,F=torch.nn.functional,gen=LATE_MODULE,NOISE=8,SIDE_DIM=59,K=8)
    exec(compile(tree,str(path),'exec'),env)
    return NS(**{k:env[k] for k in names})


def safe_core(fold, base, proposed, boxes, banks, draws):
    head = margins.MarginSVM(np.vstack((fold.x[:,3:],base[:,3:])),
                            margins.late_y(fold.y,len(base)),fold.keys[1])
    projected = []
    for bank,draw,box in zip(banks,draws,boxes):
        rows = fold.plan['donor']==bank.tool
        projected.append(margins.wear_projection(base[rows,3:],proposed[rows],box,
                                                bank.glimit[3:],bank.rcoef[3:]))
    return margins.protect(head,base[:,3:],np.vstack(projected),len(fold.x))


def pairing(bank, force, core, seed):
    m, sd = bank.x.mean(0), np.maximum(bank.x.std(0),.05)
    x = (bank.x-m)/sd
    reg = Ridge(alpha=10.,solver='svd').fit(x[:,:3],x[:,3:])
    expected = reg.predict((force-m[:3])/sd[:3])
    obs = (core-m[3:])/sd[3:]
    rng = np.random.default_rng(seed+bank.tool+109)
    rmse = lambda a: float(np.mean((a-expected)**2)**.5)
    return dict(intact_rmse=rmse(obs),shuffled_rmse=float(np.mean([rmse(obs[rng.permutation(len(obs))]) for _ in range(32)])),
                force_sd_ratio=float(np.mean(force.std(0)/sd[:3])),
                core_sd_ratio=float(np.mean(core.std(0)/sd[3:])))


def movement(step):
    return dict(full=int((step==1).sum()),partial=int(((step>0)&(step<1)).sum()),rollback=int((step==0).sum()))


def save_state(path, state):
    tmp=path.with_suffix('.tmp.pt')
    torch.save(state,tmp)
    os.replace(tmp,path)


def run(dataset, held):
    fold = Fold(dataset,held)
    banks, draws = fold.samples()
    spectra = [fold.sourcespec(b) for b in banks]
    hashes = {name:digest(HERE/name) for name in ('generator.py','protocol.py','run.py','实验约定.json')}
    n = sum(len(d['wear']) for d in draws)
    boxes = [d['wear_x'][:,3:] for d in draws]
    for seed in SEEDS:
        dest = fold.dest/f'seed_{seed}.npz'
        receipt = dest.with_suffix('.json')
        weights = fold.dest/f'weights_{seed}.pt'
        if receipt.exists():
            audit=read(receipt)
            if (audit['scripts']==hashes and audit['result']==digest(dest) and audit['weights']==digest(weights)
                and audit['locks']==fold.audit_sha):
                print(dataset,held,seed,'already sealed',flush=True)
                continue
        archive = fold.generated/f'features_{seed}.npz'
        with np.load(archive) as z:
            abase,acore,astep,aspec = [z[k] for k in ('anchor','core','step','spectrum')]
        a_out = fold.predict(abase,acore)
        fold.check_original(seed,a_out)
        assert len(abase)==n and len(acore)==n
        anew=[]; ahead=[]; aspect=[]; bundle=[]; logs=[]; states={}
        for b,d,s in zip(banks,draws,spectra):
            a,alog = LATE_MODULE.generate(b,d,seed,serial=True,monotone=.5)
            native = original_head(b.x.shape[1]-3)
            trip = native.Triplets(b,dict(rows=b.row,side=s))
            f,ss,_,hlog = native.fit_head(trip,d,a[:,:3],seed,True)
            anew.append(a); ahead.append(f[:,3:]); aspect.append(ss)
            base,core,spec,z,z0,zc,log,state = generator.generate(b,d,s,seed)
            log['A_warm_loss'] = alog['loss_final']
            log['A_head_loss'] = hlog['generator_loss']
            logs.append(log)
            states[str(b.tool)] = state
            bundle.append((base,core,spec,z,z0,zc))
        base,raw,spec,z,z0,zc = map(np.vstack,zip(*bundle))
        assert len(base)==n
        ref_base = np.vstack(anew)
        ref_core,ref_step = safe_core(fold,ref_base,np.vstack(ahead),boxes,banks,draws)
        replay = dict(warm=float(np.max(abs(ref_base-abase))),core=float(np.max(abs(ref_core-acore))),
                      spec=float(np.max(abs(np.vstack(aspect)-aspec))),step_mismatch=int((ref_step!=astep).sum()))
        replay_out = fold.predict(ref_base,ref_core)
        replay['direct_mismatch'] = int(np.count_nonzero(replay_out['direct']!=a_out['direct']))
        replay['final_mismatch'] = int(np.count_nonzero(replay_out['confirmed_primary']!=a_out['confirmed_primary']))
        protected, step = safe_core(fold,base,raw,boxes,banks,draws)
        # Secondary control removes the last interpolation dependency at deployment,
        # while leaving the original quantitative wear and SVM margin safeguards enabled.
        own_boxes = [base[fold.plan['donor']==b.tool,3:] for b in banks]
        strict, strictstep = safe_core(fold,base,raw,own_boxes,banks,draws)
        out = fold.predict(base,protected)
        strict_out = fold.predict(base,strict)
        for b,d,log in zip(banks,draws,logs):
            rows = fold.plan['donor']==b.tool
            log['A_pairing'] = pairing(b,abase[rows,:3],acore[rows],seed)
            log['B_pairing'] = pairing(b,base[rows,:3],protected[rows],seed)
            log['A_final_order'] = b.order_stats(np.c_[abase[rows,:3],acore[rows]],d['cond'])
            log['B_final_order'] = b.order_stats(np.c_[base[rows,:3],protected[rows]],d['cond'])
            log['A_steps'] = movement(astep[rows])
            log['B_steps'] = movement(step[rows])
        values=dict(ids=fold.ids,donor=fold.plan['donor'],left=fold.plan['left'],right=fold.plan['right'],
                    wear=fold.plan['wear'],A_base=abase,A_core=acore,A_step=astep,A_spec=aspec,
                    B_base=base,B_core_raw=raw,B_core=protected,B_step=step,B_spec=spec,
                    B_strict_core=strict,B_strict_step=strictstep,z=z,z0=z0,zc=zc)
        for tag,p in (('A',a_out),('B',out),('strict',strict_out)):
            values.update({tag+'_'+k:v for k,v in p.items() if k!='ids'})
        atom_npz(dest,**values)
        save_state(weights,states)
        dump(receipt, dict(dataset=dataset,held=held,seed=seed,n_real=len(fold.x),n_test=len(fold.ids),
                           late_synthetic=n,synthetic_by_stage=[0,0,n],donors=fold.donors,
                           locks=fold.audit_sha,scripts=hashes,original_archive=digest(archive),
                           original_retraining=replay,reference_file_decisions_verified=True,
                           result=digest(dest),weights=digest(weights),donor_logs=logs))
        print(dataset,held,seed,'paired predictions sealed; A replay',replay,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=SETS)
    p.add_argument('held',type=int,nargs='+')
    args=p.parse_args()
    assert set(args.held)<=set(SETS[args.dataset])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        for held in args.held:
            run(args.dataset,held)
