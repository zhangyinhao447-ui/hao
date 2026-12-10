"""Offline ceilings for a common two-threshold rule given exact measured wear."""
import numpy as np
import pandas as pd

from score import HERE, PRIOR, TOOLS


def best_thresholds(x, labels):
    order=np.argsort(x,kind='stable');z=x[order];y=labels[order]
    # Only cuts separated by unequal measured wear can be split by a scalar threshold.
    possible=np.r_[0,1+np.flatnonzero(np.diff(z)>0.),len(x)]
    lo,hi=np.triu_indices(len(possible),1);lo=possible[lo];hi=possible[hi]
    counts=np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[y],axis=0)))
    hits=counts[lo,0]+counts[hi,1]-counts[lo,1]+counts[-1,2]-counts[hi,2]
    at=int(hits.argmax());mid=np.r_[-np.inf,(z[:-1]+z[1:])/2.,np.inf];return mid[[lo[at],hi[at]]]


def audit():
    df=pd.read_csv(PRIOR/'prepared/cuts.csv',usecols=['tool','wear','stage_code']);tool=df.tool.to_numpy();y=df.stage_code.to_numpy()
    vb=df.wear.to_numpy();unit=df.groupby('tool').wear.transform(lambda s:(s-s.min())/(s.max()-s.min())).to_numpy()
    out=[]
    for field,obs in [('measured_um',vb),('observed_wear_range',unit)]:
        for name in ('oracle_common','source_only'):
            for held in TOOLS:
                tr=np.ones(len(y),dtype=bool) if name=='oracle_common' else tool!=held;te=tool==held
                thresholds=best_thresholds(obs[tr],y[tr]);pred=np.digitize(obs[te],thresholds);correct=int(np.count_nonzero(pred==y[te]));n=len(pred)
                out.append(dict(method=name,observation=field,tool=held,first=thresholds[0],second=thresholds[1],n=n,correct=correct,accuracy=100*correct/n))
    table=pd.DataFrame(out);table.to_csv(HERE/'准确光学磨损量的统一阈值离线上限.csv',index=False,encoding='utf-8-sig');return table


if __name__=='__main__':print(audit().groupby(['method','observation']).accuracy.mean().round(3))
