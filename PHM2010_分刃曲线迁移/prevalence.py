"""Estimate unlabelled class prevalences by matching class-conditional feature distributions."""
from itertools import combinations
import numpy as np
from scipy.linalg import solve
from ordinal import ranks


def embedding(train,target):
    pool=np.concatenate(train);lo,md,hi=np.quantile(pool,[.12,.5,.88],axis=0);scale=np.maximum(hi-lo,.01*np.maximum(abs(md),1e-3))
    dim=pool.shape[1];rng=np.random.default_rng(76353);W=rng.normal(size=(dim,128))/np.sqrt(dim);offset=rng.uniform(0,2*np.pi,128)
    def compute(x):
        z=np.clip((x-md)/scale,-5,5);u=np.tanh(z/2.)
        moments=np.column_stack((u,u*u,np.tanh(3*(z+.4)),np.tanh(3*(z-.4))))/np.sqrt(4*dim)
        kernels=np.column_stack((np.cos(z@W+offset),np.cos((2*z)@W+offset)))/np.sqrt(256)
        return np.column_stack((moments,kernels))
    return [compute(x) for x in train],compute(target)


def simplex(G,rhs):
    """Solve all tiny positive simplex quadratics, including boundary solutions."""
    n,m=rhs.shape;best=np.full(n,np.inf);out=np.empty((n,m))
    for size in range(1,m+1):
        for subset in combinations(range(m),size):
            ix=np.array(subset);gram=G[np.ix_(ix,ix)];A=np.linalg.inv(gram);v=rhs[:,ix]@A
            normal=A.sum(0);v-=(v.sum(1,keepdims=True)-1)*normal/normal.sum()
            loss=np.einsum('ij,ij->i',v@gram-2*rhs[:,ix],v);use=(v.min(1)>=-1e-8)&(loss<best)
            if use.any():
                best[use]=loss[use];out[use]=0;out[np.ix_(use,ix)]=v[use]
    assert np.isfinite(best).all() and np.max(abs(out.sum(1)-1))<1e-7
    return out.clip(0,1)


def solve_mixture(embeddings,ys,hs,query,bins,nuisance):
    atoms=[];domain=[]
    for z,y,h in zip(embeddings,ys,hs):
        labels=y.copy()*bins
        if bins==2:
            for k in range(3):labels[y==k]+=(ranks(h[y==k])>.5).astype(int)
        atoms.append(np.stack([z[labels==j].mean(0) for j in range(3*bins)]))
        # Difference between disjoint source sub-blocks represents estimation scatter.
        for j in range(3*bins):
            ids=np.flatnonzero(labels==j);ids=ids[np.argsort(h[ids],kind='stable')];part=(np.arange(len(ids))//5)%2==0
            if part.any() and (~part).any():domain.append(.3*(z[ids[part]].mean(0)-z[ids[~part]].mean(0)))
    A=np.mean(atoms,axis=0)
    if len(atoms)>1:domain.extend(list(atoms[0]-atoms[1]))
    center=A.mean(0);A=A-center;T=query-center
    if nuisance and domain:
        D=np.stack(domain);_,s,v=np.linalg.svd(D,full_matrices=False);weight=nuisance*s*s/(s*s+.003)
        A-=((A@v.T)*weight)@v;T-=((T@v.T)*weight)@v
    # Shrink each second moment relative to the between-class energy, in its own units.
    gram=A@A.T;lam=max(float(np.trace(gram)/len(gram))*.015,1e-7);G=gram+lam*np.eye(len(gram));rhs=T@A.T+lam/len(gram)
    prob=simplex(G,rhs);return prob.reshape(len(prob),3,bins).sum(2)


def hypotheses(train,target,ys,hs,queries=None):
    # queries can contain labelled validation-source mixtures. Formal target prediction
    # passes None and has access to a single unlabelled marginal mean only.
    out={}
    for name in train[0]:
        z,t=embedding([a[name] for a in train],target[name]);q=t.mean(0,keepdims=True) if queries is None else queries@t
        for bins in (1,2):
            for alpha in (0.,.85):
                p=solve_mixture(z,ys,hs,q,bins,alpha);out[name,str(bins),str(alpha)]=p[:,:2].cumsum(1)
    return out


def validation_bags(y):
    rng=np.random.default_rng(31821);prior=np.bincount(y,minlength=3)/len(y)
    # The same 60 prospective source mixtures cover common and rare stages in every fold.
    q=.06+.82*rng.dirichlet([1.3,1.3,1.3],size=60);q=np.vstack((prior,q));weights=np.zeros((len(q),len(y)))
    for k in range(3):weights[:,y==k]=q[:,[k]]/(y==k).sum()
    assert np.allclose(weights.sum(1),1.);return weights,q[:,:2].cumsum(1)


def stable(v):
    a=np.clip(v[0],.08,.80);return np.array([a,np.clip(v[1],a+.10,.93)])
