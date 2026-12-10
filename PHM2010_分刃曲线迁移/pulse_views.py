"""Two real, interleaved revolution views from each original 4,096-point record."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tooth_features import CACHE, ROOT, cycles, sha, dump


def views(w,f):
    c=cycles(np.asarray(w,float),f);result=[]
    for subset in (c[::2],c[1::2]):
        mean=subset.mean(0);sd=np.sqrt(np.mean((subset-mean)**2,axis=0))
        result.append(np.concatenate((mean,np.log(np.maximum(sd,1e-7))),axis=1))
    return result


if __name__=='__main__':
    with threadpool_limits(limits=1):
        x=np.load(CACHE/'waves.npy',mmap_mode='r');freq=np.load(ROOT/'frequency.npy')
        v=np.array([views(w,f) for w,f in zip(x,freq)],dtype='float32');assert v.shape==(945,2,3,6,48)
        np.save(ROOT/'pulses.npy',v);dump(ROOT/'pulses.json',dict(source=sha(CACHE/'waves.npy'),synchronization=sha(ROOT/'ready.json'),code=sha(Path(__file__)),pulses=sha(ROOT/'pulses.npy'),shape=list(v.shape)))
        print('Two measured revolution subsets:',v.shape)
