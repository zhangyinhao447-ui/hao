"""Calibrate marginal evidence for one transition while treating the other location as a nuisance."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
import phase_validation as phase
from wear_increments import geometry


def profiles(surface,knots,j):
    grid=np.unique(knots[:,j]);evidence=np.stack([logsumexp(surface[knots[:,j]==i]*2.,axis=0)/2.-np.log(np.sum(knots[:,j]==i))/2. for i in grid]);evidence=gaussian_filter1d(evidence,1,axis=0,mode='nearest')
    lo,md,hi=np.quantile(evidence,[.1,.5,.9],axis=0);return grid,np.clip((evidence-md)/np.maximum(hi-lo,.12),-5,5)


def estimate(views,table,ref):
    n=len(ref['ht']);knots=geometry(n)[0];dest=np.arange(n+1);num=len(table);out={};diagnostics={}
    for j in (0,1):
        all_views=[];family_quality=[]
        for family,xx in views.items():
            for mode in ('linear','curved','responsive'):
                donor_profiles=[];true=[]
                for i in ref['source_rows']:
                    grid,v=profiles(phase.evaluate(xx[i],ref['hs'][i],mode),knots,j);donor_profiles.append(v);true.append(int(np.sum(table.stage_code.to_numpy()[i]<=j)))
                V=np.stack(donor_profiles);true=np.asarray(true);peaks=grid[np.argmax(V,axis=1)];errors=peaks-true[:,None];bias=np.median(errors,axis=0)
                at=np.stack([V[i,np.argmin(abs(grid-b)),:] for i,b in enumerate(true)]);rank=at.mean(0)-.3*at.std(0)
                penalty=(np.median(abs(errors),axis=0)+np.max(abs(errors-bias),axis=0))/24.;quality=rank-.65*penalty
                keep=np.argsort(quality,kind='stable')[-min(16,len(quality)):];w=np.exp(np.clip((quality[keep]-quality[keep].max())/.4,-15,0));w/=w.sum()
                g,target=profiles(phase.evaluate(xx[num:],ref['ht'],mode),knots,j);np.testing.assert_array_equal(grid,g)
                # Bias is shrunk for weakly supported features and clipped to one
                # protocol minimum phase width. The target supplies only its force curve.
                shift=.7*np.clip(bias[keep],-40,40);cal=np.column_stack([np.interp(dest+b,g,target[:,k],left=-2.,right=-2.) for b,k in zip(shift,keep)])@w
                family_quality.append(float(np.median(quality[keep])));all_views.append(cal)
        qq=np.array(family_quality);w=np.exp(np.clip((qq-qq.max())/.65,-15,0));w/=w.sum();combined=np.average(np.stack(all_views),axis=0,weights=w)
        legal=np.unique(knots[:,j]);lo,md,hi=np.quantile(combined[legal],[.1,.5,.9]);out[j]=(combined-md)/max(hi-lo,.10);diagnostics[j]=dict(feature_family_quality=family_quality,unlabelled_peak=int(legal[np.argmax(out[j][legal])]))
    return np.column_stack([out[0],out[1]]),diagnostics
