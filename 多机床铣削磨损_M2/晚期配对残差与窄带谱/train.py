"""Use the archived first stage and learn a paired conditional distribution for the second stage."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiment import HERE, OUT, CAL, SEEDS, audit, local, metadata, save_arrays, digest
from spectral import SIDE_DIM, K
from run_augmentation import fold_banks
import late_generation as gen

NOISE = 8


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


class Triplets:
    def __init__(self, bank, source):
        self.bank=bank
        np.testing.assert_array_equal(bank.row,source["rows"])
        self.side=source["side"]
        self.xmean=tensor(bank.x.mean(axis=0))
        self.xsd=tensor(np.maximum(bank.x.std(axis=0),.05))
        self.smean=tensor(self.side.mean(axis=0))
        self.ssd=tensor(np.maximum(self.side.std(axis=0),.10))
        t=(bank.time-bank.time[0])/60
        rate=bank.beta[1]+2*bank.beta[2]*t
        c=np.column_stack((bank.q,(bank.curve(bank.time)-bank.wear_center)/bank.wear_sd,np.log(np.maximum(rate,1e-6))))
        self.cmean=tensor(c.mean(axis=0))
        self.csd=tensor(np.maximum(c.std(axis=0),.05))
        self.limit=torch.cat((tensor(bank.glimit[3:])/self.xsd[3:],torch.full((SIDE_DIM,),.5)))
        self.balanced=tensor(np.r_[np.full(30,1/np.sqrt(30)),np.full(SIDE_DIM,1/np.sqrt(SIDE_DIM))])

    def side_anchor(self, intervals, alpha):
        a,b=self.bank.ends[intervals].T
        return (1-alpha[:,None])*self.side[a]+alpha[:,None]*self.side[b]

    def format(self,x,s,c,mu):
        return ((tensor(x)-self.xmean)/self.xsd,(tensor(s)-self.smean)/self.ssd,
                (tensor(c)-self.cmean)/self.csd,(tensor(mu)-self.xmean[:3])/self.xsd[:3])

    def batch(self,rng):
        b=self.bank
        ids=rng.integers(len(b.ends),size=gen.BATCH)
        r=np.array([rng.choice(b.refs[i]) for i in ids])
        a,z=b.ends[ids].T
        frac=(b.time[r]-b.time[a])/(b.time[z]-b.time[a])
        x,c,alpha,_,_=b.features(ids,frac,b.q[r])
        observed=torch.cat(((tensor(b.x[r,3:])-self.xmean[3:])/self.xsd[3:],
                            (tensor(self.side[r])-self.smean)/self.ssd),dim=1)
        return self.format(x,self.side_anchor(ids,alpha),c,b.x[r,:3]),observed,tensor(c)


def normalized_output(net,inputs,noise,data,serial):
    x,s,u,mu=inputs
    delta=mu-x[:,:3] if serial else torch.zeros_like(mu)
    h=torch.cat((x,s,u,delta,noise),dim=1)
    return torch.cat((x[:,3:],s),dim=1)+data.limit*net(h).tanh()


def rms_per_sample(differences):
    return (differences.square().mean(dim=1)+1e-8).sqrt()


def update_generator(net,critic,go,data,inputs,observed,condition,serial):
    x,s,u,mu=inputs
    n=len(x)
    pred=[normalized_output(net,inputs,torch.randn(n,NOISE),data,serial) for _ in range(2)]
    cond=torch.cat((u,mu),dim=1)
    balanced=data.balanced
    avg=(pred[0]+pred[1])*.5
    adv=-critic(torch.cat((pred[0]*balanced,cond),dim=1)).mean()
    # Learn interval-interior measurements at the SAME time/condition as the interpolated seed.
    paired=F.smooth_l1_loss(avg[:,:30],observed[:,:30])+F.smooth_l1_loss(avg[:,30:],observed[:,30:])
    energy=sum(rms_per_sample((p-observed)*balanced) for p in pred)*.5
    energy-=.5*rms_per_sample((pred[0]-pred[1])*balanced)
    anchor=torch.cat((x[:,3:],s),dim=1)
    displacement=((avg-anchor)*balanced).square().sum(1).mean()
    joint=lambda p: torch.cat((mu/np.sqrt(3),p*balanced),dim=1)
    moment=gen.moment_term(joint(pred[0]),joint(observed))
    denorm_mu=mu*data.xsd[:3]+data.xmean[:3]
    denorm_core=pred[0][:,:30]*data.xsd[3:]+data.xmean[3:]
    wear_score=torch.cat((denorm_mu,denorm_core),dim=1)@tensor(data.bank.rcoef/data.bank.wear_sd)
    delta=condition[None,:,2]-condition[:,None,2]
    valid=(delta>=gen.MIN_SPAN/data.bank.wear_sd)&(torch.cdist(condition[:,:2],condition[:,:2])<=gen.Q_MAX)
    mono=(.5*delta-(wear_score[None,:]-wear_score[:,None]))[valid].relu().mean() if valid.any() else wear_score.new_zeros(())
    loss=adv+3*paired+2*energy.mean()+.1*moment+.1*displacement+.5*mono
    go.zero_grad()
    loss.backward()
    go.step()
    return float(loss.detach())


def fit_head(data,draw,first_mu,seed,serial):
    seed_local=seed+101*data.bank.tool
    torch.manual_seed(seed_local)
    rng=np.random.default_rng(seed_local)
    outdim=30+SIDE_DIM
    net=gen.gan.network(33+SIDE_DIM+4+3+NOISE,outdim)
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    critic=gen.gan.network(outdim+7,1)
    go=torch.optim.Adam(net.parameters(),lr=.0003,betas=(0.,.9))
    co=torch.optim.Adam(critic.parameters(),lr=.0004,betas=(0.,.9))
    for _ in range(gen.STEPS):
        for _ in range(2):
            inputs,obs,c=data.batch(rng)
            cond=torch.cat((inputs[2],inputs[3]),dim=1)
            with torch.no_grad():
                fake=normalized_output(net,inputs,torch.randn(len(c),NOISE),data,serial)
            dl=gen.gan.critic_loss(critic,obs*data.balanced,fake*data.balanced,cond)
            co.zero_grad()
            dl.backward()
            co.step()
        critic.requires_grad_(False)
        loss=update_generator(net,critic,go,data,inputs,obs,c,serial)
        critic.requires_grad_(True)
    assert np.isfinite(loss)
    s=data.side_anchor(draw["interval_id"],draw["wear_fraction"])
    inputs=data.format(draw["wear_x"],s,draw["cond"],first_mu)
    x,snorm,u,mu=inputs
    z=torch.randn(len(x),NOISE,generator=torch.Generator().manual_seed(seed_local+8101))
    with torch.no_grad():
        fake=normalized_output(net,inputs,z,data,serial)
        no_link=normalized_output(net,(x,snorm,u,x[:,:3]),z,data,serial)
        other_noise=normalized_output(net,inputs,-z,data,serial)
        coord=torch.cat((tensor(first_mu),fake[:,:30]*data.xsd[3:]+data.xmean[3:]),dim=1).numpy().astype(float)
        coord[:,:3]=first_mu
        side=(fake[:,30:]*data.ssd+data.smean).numpy().astype(float)
        side[:,:K]=np.clip(side[:,:K],-3.5,3.5)
        def change(other):
            return float(((fake[:,:30]-other[:,:30])*data.xsd[3:]).square().mean().sqrt())
        log=dict(donor=data.bank.tool,steps=gen.STEPS,critic_steps=2*gen.STEPS,parameters=sum(p.numel() for p in net.parameters()),
                 generator_loss=loss,link_rms=change(no_link),noise_flip_rms=change(other_noise),**data.bank.order_stats(coord,draw["cond"]))
    assert np.isfinite(coord).all() and np.isfinite(side).all()
    assert np.all(abs(coord[:,3:]-draw["wear_x"][:,3:])<=data.bank.glimit[3:]+5e-6)
    return coord,side,s,log


def run(held):
    meta,process=metadata()
    b,_,plan=audit.fold(held)
    banks,draws=fold_banks(b,meta,process,held)
    tr,te,x,v,y=b["tr"],b["te"],b["source_x"],b["target_x"],b["source_y"]
    donors=[bank.tool for bank in banks]
    assert set(donors)=={4,5,6}-{held} and not np.intersect1d(tr,te).size
    for k in draws[0]:
        np.testing.assert_array_equal(plan[k],np.concatenate([d[k] for d in draws]))
    assert all((meta.iloc[plan[z]].stage_code==2).all() for z in ("left","right"))
    source_paths=[OUT/f"source_spectrum_T{donor}.npz" for donor in donors]
    data=[Triplets(bank,audit.data(path)) for bank,path in zip(banks,source_paths)]
    lockpath=CAL/"results"/"locked.json"
    config=json.loads(lockpath.read_text(encoding="utf8"))["folds"][str(held)]
    assert config["real_mapping"]==digest(local.old_paths(held)["E"])
    old_zero=audit.data(CAL/"results"/f"fit_T{held}_s0.npz")
    _,keys,_=local.exp.params(held)
    yy=np.r_[y,np.full(len(plan["donor"]),2,dtype=int)]
    side=old_zero["side"]
    for z,ref in ((tr,old_zero["tr"]),(te,old_zero["te"])):
        np.testing.assert_array_equal(z,ref)
    def fit_svm(fake):
        scores=local.exp.readout(x if fake is None else np.vstack((x,fake)),v,y if fake is None else yy,keys)
        return local.combine(local.exp.fuse(scores,config["weight"]).argmax(1),side)
    ref_real=fit_svm(None)
    ref_wear=fit_svm(plan["wear_x"])
    np.testing.assert_array_equal(ref_real,old_zero["pred_real"])
    np.testing.assert_array_equal(ref_wear,old_zero["pred_wear"])
    for seed in SEEDS:
        fitpath=CAL/"results"/f"fit_T{held}_s{seed}.npz"
        baseline=audit.data(fitpath)
        old_features=baseline["features_mono"]
        values=dict(tr=tr,te=te,donor=plan["donor"],left=plan["left"],right=plan["right"],
                    pred_real=ref_real,pred_wear=ref_wear,features_wear=plan["wear_x"])
        for arm in ("single","mono"):
            feature=baseline[f"features_{arm}"]
            pred=fit_svm(feature)
            np.testing.assert_array_equal(pred,baseline[f"pred_{arm}"])
            values.update({f"features_{arm}":feature,f"pred_{arm}":pred})
        mu_only=np.column_stack((old_features[:,:3],plan["wear_x"][:,3:]))
        values.update(features_mu_only=mu_only,pred_mu_only=fit_svm(mu_only))
        logs={}
        for arm,serial in (("parallel",False),("revised",True)):
            fs,ss,sa,logs[arm]=[],[],[],[]
            for bank,draw,trip in zip(banks,draws,data):
                mask=plan["donor"]==bank.tool
                f,s,s0,log=fit_head(trip,draw,old_features[mask,:3],seed,serial)
                fs.append(f); ss.append(s); sa.append(s0); logs[arm].append(log)
            fake=np.vstack(fs)
            np.testing.assert_array_equal(fake[:,:3],old_features[:,:3])
            values.update({f"features_{arm}":fake,f"spec_{arm}":np.vstack(ss),f"pred_{arm}":fit_svm(fake)})
            if "spec_anchor" in values:
                np.testing.assert_array_equal(values["spec_anchor"],np.vstack(sa))
            values["spec_anchor"]=np.vstack(sa)
        path=OUT/f"comparison_T{held}_s{seed}.npz"
        save_arrays(path,values,dict(held=held,seed=seed,donors=donors,counts=[0,0,len(plan["donor"])],
            mapping=config["real_mapping"],lock=digest(lockpath),original_fit=digest(fitpath),endpoints=digest(local.old_paths(held)["F"]),
            spectral_inputs={p.name:digest(p) for p in source_paths},fit_rules=digest(HERE/"train.py"),logs=logs))
        print(f"T{held}, seed {seed}: both local models trained for donors {donors}, archived controls reproduced",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=(4,5,6))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(p.parse_args().held)
