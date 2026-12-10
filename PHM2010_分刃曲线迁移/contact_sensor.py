"""Resolve broad contact and peaked loading within a tooth passage. Force-only observations."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from tooth_features import CACHE, ROOT, cycles, dump, sha


@lru_cache(maxsize=1)
def templates():
    phase=(np.arange(48)+.5)/48
    designs=[];parameters=[]
    for center in (.42,.50,.58):
        for width in (.38,.53,.68,.83,.98):
            for skew in (-.35,0.,.35):
                rel=(phase-center)/width
                gate=expit(38*(rel+.5))*expit(38*(.5-rel))
                peak=gate*np.maximum(1-4*rel**2,0.)*(1+skew*rel)
                designs.append(np.column_stack((np.ones(48),gate,peak)))
                parameters.append((center,width,skew))
    design=np.stack(designs)
    assert np.min(np.linalg.svd(design,compute_uv=False))>.20
    return design,np.linalg.pinv(design),np.array(parameters)


def representation(profile):
    # The coefficients describe the recorded force shape; absolute spindle angle,
    # immersion and physical chip thickness are not measured in this protocol.
    designs,solvers,parameters=templates()
    wave=profile.reshape(9,48).T
    beta=solvers@wave
    error=(designs@beta-wave[None,:,:])**2
    scale=np.maximum(np.var(wave,axis=0),np.median(np.var(wave,axis=0))*.08+1e-8)
    mse=(error/scale).mean((1,2)); weight=np.exp(-(mse-mse.min())/.018);weight/=weight.sum()
    coefficient=np.einsum('k,kcd->cd',weight,beta).reshape(3,3,3)
    floor,edge,peak=coefficient
    norm=lambda a:np.linalg.norm(a,axis=1)
    ed,pk=norm(edge),norm(peak);sumload=np.maximum(ed+pk,1e-6)
    angle=(edge*peak).sum(1)/np.maximum(ed*pk,.0001)
    geom=weight@parameters
    def flatten(a):return np.concatenate((a.mean(0).ravel(),a.ravel()))
    words={
        'edge':flatten(np.column_stack((edge,ed,np.abs(edge),norm(floor+edge)))),
        'peak':flatten(np.column_stack((peak,pk,np.abs(peak),norm(edge+peak)))),
        'relation':np.r_[flatten(np.column_stack((ed/sumload,angle,edge/sumload[:,None],peak/sumload[:,None]))),geom],
    }
    words['joint']=np.concatenate(list(words.values()))
    return words,geom,float(weight@mse)


def prepare():
    waves=np.load(CACHE/'waves.npy',mmap_mode='r');f=np.load(ROOT/'frequency.npy')
    obs={};scatter={};quality=[]
    for x,s in zip(waves,f):
        rev=cycles(np.asarray(x,float),s)
        half=[representation(np.median(rev[j::2],axis=0)) for j in range(2)]
        for k in half[0][0]:
            pair=np.stack([v[0][k] for v in half]);obs.setdefault(k,[]).append(pair.mean(0));scatter.setdefault(k,[]).append(np.abs(pair[0]-pair[1]))
        quality.append([v[2] for v in half])
    out={k:np.stack(v).astype('float32') for k,v in obs.items()}
    out.update({'noise_'+k:np.stack(v).astype('float32') for k,v in scatter.items()});out['residual']=np.asarray(quality,'float32')
    assert all(len(v)==945 and np.isfinite(v).all() for v in out.values())
    dst=ROOT/'contact.npz';np.savez_compressed(dst,**out);dump(ROOT/'contact.json',dict(code=sha(Path(__file__)),waves=sha(CACHE/'waves.npy'),frequency=sha(ROOT/'frequency.npy'),output=sha(dst),relative_residual_quantiles=np.quantile(quality,[.1,.5,.9]).tolist()))
    print('Decomposed',len(waves),'real central force windows',np.quantile(quality,[.1,.5,.9]),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
