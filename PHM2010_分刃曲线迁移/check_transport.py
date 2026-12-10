"""Offline check of the class-conditional invariance assumed by prevalence matching."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import curve_evidence as ce
from prevalence import embedding
from score import HERE,OLD,PRIOR,TOOLS,load,sha


def inspect():
    m=load(HERE/'复算核验.json');assert m['records_sha256']==sha(HERE/'逐切次预测.csv.gz')
    truth=pd.read_csv(PRIOR/'prepared/cuts.csv');tables=[]
    mu=np.load(PRIOR/'prepared/means.npy');order=np.load(OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    gx=np.load(HERE/'features/geometry.npy',mmap_mode='r').mean(1)
    for held in TOOLS:
        src=[g for _,g in truth[truth.tool!=held].groupby('tool')];dest=truth[truth.tool==held].sort_values('run');yy=dest.stage_code.to_numpy()
        for name,features in (('三均值',mu),('主轴阶次',ce.sensor_summary(mu,order)),('分齿力形状',gx)):
            s,t=embedding([features[z.signal_row] for z in src],features[dest.signal_row]);scls=np.mean([[a[g.stage_code.to_numpy()==k].mean(0) for k in range(3)] for a,g in zip(s,src)],axis=0)
            tcls=np.stack([t[yy==k].mean(0) for k in range(3)]);D=np.linalg.norm(tcls[:,None]-scls[None,:],axis=-1)
            prop=np.bincount(yy,minlength=3)/len(yy);residual=np.linalg.norm(t.mean(0)-prop@scls)
            # Same-cutter comparison uses disjoint alternating blocks with identical class weights.
            left=[];right=[]
            for k in range(3):
                a=t[yy==k];blk=(np.arange(len(a))//6)%2==0;left.append(a[blk].mean(0));right.append(a[~blk].mean(0))
            typical=np.linalg.norm(prop@(np.stack(left)-np.stack(right)))
            for k in range(3):tables.append(dict(tool=held,view=name,target_stage=k,nearest_source_stage=int(np.argmin(D[k])),distance_early=D[k,0],distance_middle=D[k,1],distance_late=D[k,2],
                true_prior_residual=residual,target_split_reference=typical))
    table=pd.DataFrame(tables);table.to_csv(HERE/'类条件特征分布离线检查.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    wrong=pd.read_csv(HERE/'所有完整候选共同误判.csv');counts=wrong.groupby(['tool','cut','truth']).seed.nunique().reset_index();stable=counts[counts.seed==3].sort_values(['tool','cut']);ranges=[]
    for (t,y),g in stable.groupby(['tool','truth']):
        rr=g.cut.to_numpy();chunks=np.split(rr,np.flatnonzero(np.diff(rr)>1)+1)
        for v in chunks:ranges.append(dict(tool=int(t),stage=int(y),first_cut=int(v[0]),last_cut=int(v[-1]),n=int(len(v))))
    ranges=pd.DataFrame(ranges);ranges.to_csv(HERE/'持续共同误判区间.csv',index=False,encoding='utf-8-sig')
    print(table[(table.tool==4)&(table.target_stage==0)].round(3).to_string(index=False));print(ranges[ranges.tool==4].sort_values('n',ascending=False).head(6).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):inspect()
