"""Distil source-only vibration and AE measurements into the force Tucker projector."""
import numpy as np
from sklearn.linear_model import Ridge
import curve_evidence as ce
from common_phm import exp
from ordinal import ranks
from transfer_fix import multi_project,gram


def outcomes(table):
    y=table.stage_code.to_numpy();w=table.wear.to_numpy();f=table[['flute_1','flute_2','flute_3']].to_numpy();d=table.tool.to_numpy();out=np.zeros((len(y),7))
    out[:,0]=y==0;out[:,1]=y==2
    for k in np.unique(d):
        i=np.flatnonzero(d==k);assert np.all(np.diff(table.run.to_numpy()[i])>0)
        base=w[i];lo,hi=np.quantile(base,[.01,.99]);u=(base-lo)/max(hi-lo,1.)
        Q=ce.geometry(len(i))[0];out[i,2]=u;out[i,3]=u-Q@(Q.T@u);out[i,4:]=(np.sort(f[i],axis=1)-lo)/max(hi-lo,1.)
    return out


def signal_regression(s,t,Y):
    lo,md,hi=np.quantile(s,[.1,.5,.9],axis=0);span=np.maximum(hi-lo,np.maximum(.01*abs(md),1e-4))
    def encode(a):
        z=np.clip((a-md)/span,-4,4);return np.column_stack((z,np.tanh(2*z),.35*z*np.tanh(z)))
    model=Ridge(alpha=.25*len(s),solver='cholesky').fit(encode(s),Y)
    return model.predict(encode(t))


def teacher(table,side):
    targets=outcomes(table)
    if side is None:return targets,targets.copy()
    # Only source rows enter this function; the test-time API has no such argument.
    assert side.shape==(len(table),4,66,8)
    z=np.column_stack((side[:,:,:65,7].reshape(len(table),-1),np.median(side[:,:,:65,:7],axis=-1).reshape(len(table),-1)))
    domains=table.tool.to_numpy();groups=domains if len(set(domains))>1 else table.run.to_numpy()//14%4
    prediction=np.zeros_like(targets)
    for g in sorted(set(groups)):
        hold=groups==g;prediction[hold]=signal_regression(z[~hold],z[hold],targets[~hold])
    return targets,prediction


def projector(f,table,T,P):
    s,t=f.s.numpy(),f.t.numpy();base=[np.asarray(u,'float32') for u in f.factors];d=table.tool.to_numpy();patterns=[]
    for k in sorted(set(d)):
        i=np.flatnonzero(d==k)
        def standard(z):return (z-z.mean(0))/np.maximum(z.std(0),.045)
        true,priv=standard(T[i]),standard(P[i]);agree=np.maximum(np.mean(true*priv,axis=0),0.)
        signals=np.column_stack((true,.85*priv*agree));z=s[i].reshape(len(i),-1)
        patterns.append((signals.T@z/len(i)).reshape(signals.shape[1],*s.shape[1:]).astype('float32'))
    signals=np.mean(patterns,axis=0);axes=[]
    for j,u in enumerate(base,1):
        if u.shape[0]==u.shape[1]:axes.append(u);continue
        c=gram(multi_project(signals,base,skip=j),j);ss=gram(multi_project(s,base,skip=j),j,f.weights);tt=gram(multi_project(t,base,skip=j),j)
        m=.75*(u@u.T)+c+.15*(ss+tt)
        if len(patterns)>1:m-=.15*gram(multi_project(patterns[0]-patterns[1],base,skip=j),j)
        _,v=np.linalg.eigh(m);q=v[:,-u.shape[1]:];a,_,b=np.linalg.svd(q.T@u,full_matrices=False);q=q@a@b
        np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=2e-5);axes.append(q)
    x,v=multi_project(s,axes).reshape(len(s),-1),multi_project(t,axes).reshape(len(t),-1)
    x,v,_=exp.weighted_scale(x.astype(float),v.astype(float),f.weights);return np.column_stack((f.mu,x)),np.column_stack((f.target_mu,v))


def estimates(x,v,table,T,P,ref):
    # Standardize the response range inside each observed donor. The student predicts
    # the latent wear coordinate and soft stage evidence from force only on a new tool.
    blend=T.copy();d=table.tool.to_numpy()
    for k in sorted(set(d)):
        i=np.flatnonzero(d==k);tp=T[i];pp=P[i];st=tp.std(0);sp=pp.std(0);corr=np.clip(((tp-tp.mean(0))*(pp-pp.mean(0))).mean(0)/np.maximum(st*sp,1e-5),0,1)
        standardized=(pp-pp.mean(0))/np.maximum(sp,.04)*st+tp.mean(0);alpha=.4*corr;blend[i]=(1-alpha)*tp+alpha*standardized
    pred=signal_regression(x,v,blend);h=ref['ht'];q=np.argsort(h,kind='stable');curve=pred[q,2];pr=ce.projection(curve[:,None])[:,0]
    per=ce.projection(pred[q,4:]).mean(1);curv=ce.projection(pred[q,3:4])[:,0]
    score=np.column_stack((pred[:,0],1.-pred[:,0]-pred[:,1],pred[:,1]));from ordinal import score_knots
    return dict(continuous=ce.location(.6*pr+.25*per+.15*curv),teacher_stages=score_knots(h,score),reference=ref['proxy'])
