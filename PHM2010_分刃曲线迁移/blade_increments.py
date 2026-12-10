"""Transfer real optical wear increments per flute; aggregate on a common donor wear scale."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
import flute_history as fh
import transition_pairs as tp
import wear_increments as inc


def trajectory(raw,h):
    track,order=fh.track(raw,h);z=np.empty_like(track);z[order]=track
    return z,track,order


def inputs(z,global_core,j,h):
    # The other measured teeth give an internal reference for runout and wear load-sharing.
    local=z[:,j];mean=z.mean(1);relative=(local-mean)/np.maximum(np.median(abs(z),axis=(0,1)),.08)
    return {'tooth':tp.measurements(np.column_stack((local,relative)),h),
            'joint':tp.measurements(np.column_stack((local,relative,global_core)),h)}


def outcomes(pairs,width,parent):
    span=max(np.quantile(parent,.98)-np.quantile(parent,.02),1.);w=gaussian_filter1d(width[pairs['order']]/span,3,mode='nearest');left,right=pairs['left'],pairs['right'];rate=(w[right]-w[left])*len(w)/(right-left)
    return np.column_stack((rate,np.log(np.maximum(rate,.025))))


def fit(sources,targets):
    X=np.vstack([p['data'] for p,r in sources]);y=np.vstack([r for p,r in sources]);center=np.median(X,axis=0);lo,hi=np.quantile(X,[.1,.9],axis=0);sd=np.maximum(hi-lo,.10)
    xs=np.clip((X-center)/sd,-5,5);groups=np.split(xs,np.cumsum([len(r) for _,r in sources])[:-1]);corr=[]
    for g,(_,r) in zip(groups,sources):
        xx=g-g.mean(0);rr=r-r.mean(0);corr.append((xx.T@rr)/np.maximum(np.sqrt(np.sum(xx**2,axis=0)[:,None]*np.sum(rr**2,axis=0)),.0001))
    c=np.stack(corr);q=(abs(c.mean(0))/(.18+c.std(0))).mean(1);dim=np.argsort(q,kind='stable')[-min(72,len(q)):]
    centers=np.vstack([g[np.linspace(0,len(g)-1,18).astype(int)][:,dim] for g in groups]);gamma=.45/len(dim)
    def design(a):
        v=a[:,dim];return np.column_stack((v,2.*rbf_kernel(v,centers,gamma=gamma)))
    model=Ridge(alpha=.12*len(y),solver='cholesky').fit(design(xs),y);cut=np.quantile(y,[.003,.997],axis=0);rates=[]
    for pp in targets:
        a=np.clip((pp['data']-center)/sd,-5,5);r=np.clip(model.predict(design(a)),cut[0],cut[1]);rates.append(np.column_stack((np.maximum(r[:,0],.015),np.exp(r[:,1]))))
    out=np.mean(rates,axis=0)
    return .5*(out[:,0]+out[:,1])


def surface(rates,n):
    knots,X,cells,inv,w=inc.geometry(n);rhs=X.T@(w*rates);coef=np.einsum('nij,nj->ni',inv,rhs[cells]);res=w@(rates*rates)-np.sum(coef*rhs[cells],axis=1);s=np.cumsum(coef,axis=1)
    merit=-res-.3*np.sum(np.minimum(s,0)**2,axis=1)-.12*(np.maximum(s[:,1]-s[:,0],0)**2+np.maximum(s[:,1]-s[:,2],0)**2)
    lo,md,hi=np.quantile(merit,[.1,.5,.9]);return (merit-md)/max(hi-lo,.002)


def estimates(raw,table,ids,source_core,test_core,ref):
    donors={name:[] for name in ('tooth','joint')};targets={name:[] for name in donors};matches=[]
    for ii in ref['source_rows']:
        gr=table.iloc[ii];parent=gr.wear.to_numpy();flute=gr[['flute_1','flute_2','flute_3']].to_numpy();h=ref['hs'][ii];z,seq,order=trajectory(raw[gr.signal_row.to_numpy()],h)
        perm,w=fh.match(seq,flute[order]);width=sum(weight*flute[:,p] for weight,p in zip(w,perm));np.testing.assert_allclose(width.mean(1),parent,atol=1e-6);matches.append(w.tolist())
        for j in range(3):
            p=inputs(z,source_core[ii],j,h)
            for name in donors:donors[name].append((p[name],outcomes(p[name],width[:,j],parent)))
    ht=ref['ht'];z,seq,order=trajectory(raw[ids],ht)
    for j in range(3):
        p=inputs(z,test_core,j,ht)
        for name in donors:targets[name].append(p[name])
    s={name:surface(fit(donors[name],targets[name]),len(ht)) for name in donors};s['consensus']=(s['tooth']+s['joint'])/2
    return inc.geometry(len(ht))[0],s,matches
