"""Learn positive wear per cut by integrating observable damage over an entire source trajectory."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from incumbent import ce


def views(observations,location,modality='force'):
    channels=[0,1,2,7] if modality=='force' else [3,4,5,6,8]
    # n, position, half, sensor, feature. Keep both disjoint measured halves.
    z=np.take(observations,channels,axis=3).astype(float)
    if location=='central':
        return z[:,3].reshape(len(z),2,-1)
    front=z[:,:2].mean(1);back=z[:,-2:].mean(1);mid=z[:,2:5].mean(1)
    drift=back-front;curvature=.5*(back+front)-mid
    scatter=np.median(abs(z-np.median(z,axis=1,keepdims=True)),axis=1)
    shape=np.concatenate((drift,curvature,scatter),axis=-1)
    if location=='travel':shape=np.concatenate((np.median(z,axis=1),shape),axis=-1)
    return shape.reshape(len(z),2,-1)


def normalize(x,h):
    order=np.argsort(h,kind='stable');x=x[order];m=x.mean(1);low,mid,high=np.quantile(m,[.1,.5,.9],axis=0)
    noise=np.median(abs(x[:,0]-x[:,1]),axis=0);scale=np.maximum(high-low+noise,1e-6)
    a=np.clip((x-mid)/scale,-4.,4.)
    return gaussian_filter1d(a,3,axis=0,mode='nearest'),order


def correlation(x,y):
    a=x-x.mean(0);b=y-y.mean();return (a.T@b)/np.maximum(np.linalg.norm(a,axis=0)*np.linalg.norm(b),1e-7)


def design(source,target):
    # Select a source-reproducible relationship to optical wear rate. Ranking
    # and the geometry of the observed target trajectory require no target wear.
    block=[];effects=[];outcomes=[];critical=[]
    for x,h,wear,stages in source:
        z,order=normalize(x,h);w=wear[order];fraction=(w-w.min())/max(w.max()-w.min(),1.)
        sm=gaussian_filter1d(fraction,5.,mode='nearest');rate=np.gradient(sm)*len(sm)
        task=np.log(np.maximum(rate,.05));mean=z.mean(1);features=np.concatenate((mean,mean**2),axis=1)
        effects.append(correlation(features,task));block.append(z);outcomes.append(fraction)
        critical.append([fraction[stages[order]>=j].min() for j in (1,2)])
    effect=np.stack(effects);reliability=np.minimum(abs(effect.mean(0)),np.maximum(np.min(effect*np.sign(effect.mean(0)),axis=0),0.))
    use=np.argsort(reliability,kind='stable')[-min(32,len(reliability)):]
    def expand(a):return np.concatenate((a,a**2),axis=2)[:,:,use]
    tz,_=normalize(*target)
    return [expand(a) for a in block],expand(tz),outcomes,np.mean(critical,axis=0)


def integrate(x,beta):
    # Softmax normalisation removes the unmeasured cutter-specific scale of the
    # wear rate. The curve at the first real cut is the lower wear reference.
    eta=x[1:]@beta;cap=np.tanh(eta/4.);r=np.exp(4.*cap);r/=r.sum()
    return np.r_[0.,np.cumsum(r)],r,1.-cap**2


def objective(beta,donors,targets,penalty):
    cost=0.;gradient=np.zeros_like(beta)
    for views,truth in zip(donors,targets):
        n=len(truth)
        for x in (views[:,0],views[:,1]):
            pred,r,chain=integrate(x,beta);err=pred-truth
            # Match both integrated wear and changes over two measured spans.
            loss=40.*np.mean(err**2);derivative=80.*err/n
            for lag in (12,45):
                delta=err[lag:]-err[:-lag];factor=.13*(n/lag)**2/len(delta)
                loss+=factor*np.dot(delta,delta);derivative[lag:]+=2*factor*delta;derivative[:-lag]-=2*factor*delta
            d=derivative[1:];direction=(np.cumsum(d[::-1])[::-1]-d@pred[1:])*r*chain
            gradient+=x[1:].T@direction;cost+=loss
    count=2*len(donors);return cost/count+.5*penalty*(beta@beta),gradient/count+penalty*beta


def stable(s):
    a,m,b=np.quantile(s,[.1,.5,.9]);return (s-m)/max(b-a,.0001)


def estimate(data,table,ids,ref):
    rows=table.signal_row.to_numpy();wear=table.wear.to_numpy();y=table.stage_code.to_numpy()
    donors=[(data[rows[j]],ref['hs'][j],wear[j],y[j]) for j in ref['source_rows']]
    xs,xt,curves,q=design(donors,(data[ids],ref['ht']));n=len(ids);grid=ce.geometry(n)[-1];k=np.rint(n*grid).astype(int)
    scores={};details={}
    for strength in (.06,.35):
        fit=minimize(objective,np.zeros(xs[0].shape[2]),args=(xs,curves,strength),jac=True,method='L-BFGS-B',options={'maxiter':130,'ftol':1e-10})
        assert np.isfinite(fit.fun) and np.isfinite(fit.x).all()
        target=np.stack([integrate(xt[:,rep],fit.x)[0] for rep in (0,1)]);curve=target.mean(0)
        assert np.min(np.diff(curve))>0 and abs(curve[-1]-1.)<1e-7
        bends=stable(ce.projection(curve[:,None]).ravel());crossing=stable(-np.sum((curve[k]-q)**2,axis=1));suffix=str(strength)
        scores['bend/'+suffix]=bends;scores['relative/'+suffix]=crossing;scores['combined/'+suffix]=(bends+crossing)/2.
        details[suffix]=dict(source_rmse=[float(np.sqrt(np.mean((integrate(x.mean(1),fit.x)[0]-v)**2))) for x,v in zip(xs,curves)],
            source_optical_fractions=q.tolist(),half_agreement_rmse=float(np.sqrt(np.mean(np.diff(target,axis=0)**2))),relative_wear=curve.tolist(),optimizer_converged=bool(fit.success))
    return scores,details
