"""Per-tooth synchronous force trajectory descriptors, on the same recorded central window."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tooth_features import CACHE, ROOT, cycles, sha, dump


def geometry(w,frequency):
    c=cycles(np.asarray(w,float),frequency)
    p=np.median(c,axis=0)
    load=np.linalg.norm(p,axis=1)
    amplitude=np.maximum(load.mean(-1),1e-5)
    # Each represented segment spans one tooth period: 120 degrees for this cutter.
    # Coordinates are relative to the synchronized pulse; no absolute encoder angle is used.
    rad=np.linspace(-np.pi/3,np.pi/3,48,endpoint=False)
    xy=(p[:,0]+1j*p[:,1])*np.exp(-1j*rad)
    units=p/np.maximum(load[:,None,:],1e-5)
    seg=np.stack((xy.real,xy.imag,p[:,2],load),axis=1)
    block=seg.reshape(3,4,6,8).mean(-1)
    rising=p[:,:,:24];falling=p[:,:,24:][:,:,::-1]
    area=np.stack([.5*np.sum(p[:,a]*np.roll(p[:,b],-1,axis=1)-p[:,b]*np.roll(p[:,a],-1,axis=1),axis=1)
                   for a,b in ((0,1),(1,2),(2,0))],axis=1)
    path=np.linalg.norm(np.diff(p,axis=2),axis=1).sum(1)
    low=np.argsort(load,axis=1)[:,:12];high=np.argsort(load,axis=1)[:,-12:]
    def at(z,idx):return np.take_along_axis(z,idx[:,None,:],axis=2).mean(-1)
    return np.column_stack((block.reshape(3,-1),(block/amplitude[:,None,None]).reshape(3,-1),
                            area,area/(amplitude[:,None]**2),path/amplitude,
                            units.reshape(3,3,6,8).mean(-1).reshape(3,-1),
                            (rising-falling).reshape(3,3,4,6).mean(-1).reshape(3,-1),
                            at(p,low),at(p,high),at(units,low),at(units,high)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        w=np.load(CACHE/'waves.npy',mmap_mode='r');f=np.load(ROOT/'frequency.npy')
        g=np.stack([geometry(c,s) for c,s in zip(w,f)])
        assert np.isfinite(g).all();np.save(ROOT/'geometry.npy',g)
        dump(ROOT/'geometry.json',dict(code=sha(Path(__file__)),waves=sha(CACHE/'waves.npy'),synchronization=sha(ROOT/'ready.json'),geometry=sha(ROOT/'geometry.npy'),shape=list(g.shape)))
        print('Synchronous force trajectories',g.shape)
