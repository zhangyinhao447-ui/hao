"""Original matched GAN training with two explicit ranking margins and gradient instrumentation."""
import numpy as np
import torch
from torch import nn
from pair_readout import gen


def train(bank,draw,seed,adaptive,coefficient=.5):
    gan=gen.gan
    local_seed=seed+101*bank.tool
    rng=np.random.default_rng(local_seed)
    torch.manual_seed(local_seed)
    dim,controls=bank.x.shape[1],draw["cond"].shape[1]
    model=gen.PairGenerator(dim,controls,True)
    critics=nn.ModuleList([gan.network(3+controls,1),gan.network(dim+controls,1)])
    go=torch.optim.Adam(model.parameters(),lr=.0003,betas=(0.,.9))
    co=torch.optim.Adam(critics.parameters(),lr=.0004,betas=(0.,.9))
    scale,limit=[torch.tensor(z,dtype=torch.float32) for z in (bank.scale,bank.glimit)]
    rcoef=torch.tensor(bank.rcoef/bank.wear_sd,dtype=torch.float32)
    normalized_error=bank.details["block_oof_mae_um"]/bank.wear_sd
    valid_count,positive,inversions,nonzero_steps=0,0,0,0
    grad_base,grad_mono=[],[]
    for step in range(gen.STEPS):
        for _ in range(2):
            a,c,real=bank.training_batch(rng)
            with torch.no_grad():
                fake=model(a,c,torch.randn(len(a),gan.NOISE),limit)
            dloss=.5*(gan.critic_loss(critics[0],real[:,:3]*scale[:3],fake[:,:3]*scale[:3],c)+
                      gan.critic_loss(critics[1],real*scale,fake*scale,c))
            co.zero_grad()
            dloss.backward()
            co.step()
        critics.requires_grad_(False)
        fake=model(a,c,torch.randn(len(a),gan.NOISE),limit)
        adv=-.5*(critics[0](torch.cat((fake[:,:3]*scale[:3],c),1)).mean()+
                 critics[1](torch.cat((fake*scale,c),1)).mean())
        delta=c[None,:,2]-c[:,None,2]
        valid=(delta>=gen.MIN_SPAN/bank.wear_sd)&(torch.cdist(c[:,:2],c[:,:2])<=gen.Q_MAX)
        score=fake@rcoef
        mono=fake.new_zeros(())
        if valid.any():
            change=score[None,:]-score[:,None]
            required=(.5*delta-normalized_error).relu() if adaptive else .5*delta
            slack=(required-change)[valid]
            mono=slack.relu().mean()
            valid_count+=int(valid.sum())
            positive+=int((slack>0).sum())
            nonzero_steps+=int((slack>0).any())
            inversions+=int((change[valid]<=0).sum())
        base_loss=adv+.5*gen.moment_term(fake*scale,real*scale)+.1*((fake-a)*scale).square().sum(1).mean()
        if step%10==0:
            grad_base.append(float(torch.autograd.grad(base_loss,fake,retain_graph=True)[0].norm()))
            grad_mono.append(float(torch.autograd.grad(coefficient*mono,fake,retain_graph=True)[0].norm()) if mono.requires_grad else 0.)
        loss=base_loss+coefficient*mono
        go.zero_grad()
        loss.backward()
        go.step()
        critics.requires_grad_(True)
    with torch.no_grad():
        a,c=[torch.tensor(draw[k],dtype=torch.float32) for k in ("wear_x","cond")]
        z=torch.randn(len(a),gan.NOISE,generator=torch.Generator().manual_seed(local_seed+719))
        fake=model(a,c,z,limit)
        values=fake.numpy().astype(float)
        flat=a[:,3:]+limit[3:]*model.local_head(a[:,:3]).tanh()
        link_rms=float((fake[:,3:]-flat).square().mean().sqrt())
    assert np.isfinite(values).all() and np.all(np.abs(values-draw["wear_x"])<=bank.glimit+2e-5)
    return values,dict(steps=gen.STEPS,training_pairs=valid_count,positive_pairs=positive,inversions_train=inversions,
                       nonzero_gradient_batches=nonzero_steps,grad_base_sum=float(np.sum(grad_base)),grad_mono_sum=float(np.sum(grad_mono)),
                       audited_gradient_intervals=10,margin_error_um=bank.details["block_oof_mae_um"] if adaptive else 0.,
                       link_rms=link_rms,**bank.order_stats(values,draw["cond"]))
