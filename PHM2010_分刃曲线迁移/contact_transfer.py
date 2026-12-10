"""Learn the forward force-response curve on donors and invert it on one unlabeled tool."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

import curve_evidence as ce


def normalize(sequence,noise):
    low=np.median(sequence[:9],axis=0);high=np.median(sequence[-9:],axis=0)
    span=np.quantile(sequence,.90,axis=0)-np.quantile(sequence,.10,axis=0)
    noise=np.maximum(np.median(noise,axis=0),1e-6)
    delta=high-low;magnitude=np.maximum.reduce((abs(delta),.35*span,2*noise));orientation=np.where(delta<0,-1.,1.)
    z=np.clip((sequence-low)/(orientation*magnitude),-2.5,3.5)
    reliability=abs(delta)/magnitude
    return z,reliability,noise/magnitude


def basis(u):
    knots=np.linspace(.125,.875,7)
    # Smooth local departures from a straight sensor-to-wear relation.
    return np.column_stack((np.ones(len(u)),u,np.exp(-.5*((u[:,None]-knots)/.13)**2)))


def learn(datasets,grid):
    laws=[];weights=[];residuals=[]
    for sequence,noise,wear in datasets:
        x,stable,err=normalize(sequence,noise)
        a,b=np.median(wear[:4]),np.median(wear[-4:])
        u=np.clip((wear-a)/max(b-a,1.),0,1)
        A=basis(u);penalty=np.diag([.01,.03]+[3.]*7)
        coef=np.linalg.solve(A.T@A+penalty,A.T@x)
        predict=basis(grid)@coef
        residual=np.median(abs(A@coef-x),axis=0)
        laws.append(predict);weights.append(stable);residuals.append(residual+err)
    laws=np.stack(laws);central=np.mean(laws,axis=0)
    lack=np.maximum.reduce(residuals)+np.sqrt(((laws-central[None])**2).mean((0,1)))
    sensitivity=np.min(weights,axis=0)
    precision=sensitivity**2/(lack+.08)**2
    return central,precision


def invert(cost):
    # Monotone, bounded-slope measurement inversion. Every record contributes once.
    # The rows of cost come solely from the anonymous target force ordering.
    n,k=cost.shape;dist=np.full(k,np.inf);dist[0]=cost[0,0];back=np.zeros((n,k),dtype='int16')
    jumps=np.arange(10);index=np.arange(k)[None,:]-jumps[:,None];valid=index>=0;index=np.maximum(index,0)
    # Weak quadratic roughness avoids large isolated jumps across ambiguous portions.
    penalty=.0006*jumps[:,None]**2
    for i in range(1,n):
        candidate=np.where(valid,dist[index]+penalty,np.inf);step=np.argmin(candidate,axis=0)
        dist=cost[i]+candidate[step,np.arange(k)];back[i]=step
    loc=k-1;out=np.zeros(n,dtype=int);out[-1]=loc
    for i in range(n-1,0,-1):
        loc-=back[i,loc];out[i-1]=loc
    assert out[0]==0 and np.all(np.diff(out)>=0)
    return gaussian_filter1d(out.astype(float)/(k-1),3,mode='nearest')


def estimate(data,table,ids,h):
    grid=np.linspace(0,1,129);out={};curves={};order=np.argsort(h,kind='stable')
    for name in ('edge','peak','relation','joint'):
        src=[]
        for _,g in table.groupby('tool',sort=True):
            g=g.sort_values('run');idx=g.signal_row.to_numpy();src.append((data[name][idx],data['noise_'+name][idx],g.wear.to_numpy()))
        forward,w=learn(src,grid)
        t,stable,noise=normalize(data[name][ids[order]],data['noise_'+name][ids[order]])
        t=gaussian_filter1d(t,3,axis=0,mode='nearest');w*=stable**2/(1+noise**2)
        w/=max(w.sum(),1e-12)
        for amt,mode in ((1.,'calibrated'),(.45,'regularized')):
            response=amt*forward+(1-amt)*grid[:,None]
            delta=t[:,None]-response[None];cost=(np.sqrt(np.square(delta)+.05**2)-.05)@w
            curve=invert(cost);curves[name,mode]=curve
            out[name,mode]=ce.location(ce.projection(curve[:,None])[:,0])
    for mode in ('calibrated','regularized'):
        curve=np.median([curves[name,mode] for name in ('edge','peak','relation','joint')],axis=0)
        curves['consensus',mode]=curve;out['consensus',mode]=ce.location(ce.projection(curve[:,None])[:,0])
    return out,curves
