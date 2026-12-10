"""Only replace late-stage augmentation in the frozen incumbent."""
import contextlib
import io
import sys

import numpy as np
from sklearn import neighbors
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from common import OLD, ROOT, SEEDS, SETS, save, upstream, valid, digest, dump

sys.path.insert(0,str(OLD))
from protocol import Fold, native

cass=native(upstream('CASS','CASS.py'),'CASS',neighbors=neighbors,GaussianMixture=GaussianMixture).CASS

def generate(x,y,n,seed):
    mask=y==2
    features=np.r_[x[mask],x[~mask]]
    labels=np.r_[np.ones(mask.sum(),dtype=int),np.zeros((~mask).sum(),dtype=int)]
    gap=len(x)-2*int(mask.sum())
    assert gap>0 and n>0
    beta=min(1.,n/gap)
    np.random.seed(seed)
    rng=np.random.default_rng(seed)
    generated=[]
    with contextlib.redirect_stdout(io.StringIO()):
        while sum(map(len,generated))<n:
            values, _=cass(features,labels,beta=beta,K=6,threshold=1,n=2,N=3)
            assert np.isfinite(values).all() and (values[:,0]==1).all() and len(values)>0
            generated.append(values[:,1:])
    pool=np.concatenate(generated)
    return pool[rng.choice(len(pool),n,replace=False)],len(pool),beta

def main(verify_only=False):
    verified={}
    for ds,tools in SETS.items():
        for held in tools:
            folder=ROOT/'calibrated'/ds/str(held)
            if not verify_only and all(valid(folder/f'CASS_{s}.npz') for s in SEEDS):
                continue
            f=Fold(ds,held)
            for seed in SEEDS:
                out=folder/f'CASS_{seed}.npz'
                if not verify_only and valid(out):
                    continue
                origin=OLD/'正式结果'/ds/str(held)/f'seed_{seed}.npz'
                with np.load(origin) as a:
                    checked=f.predict(a['A_base'],a['A_core'])
                    for k in ['direct','confirmed_primary']:
                        np.testing.assert_array_equal(checked[k],a['A_'+k])
                features=[]
                stats=[]
                for donor in f.donors:
                    ix=f.dom==donor
                    n=int((f.plan['donor']==donor).sum())
                    # On PHM C1 late is the majority on that cutter. The other labeled
                    # source supplies negative neighbors; positive endpoints remain on C1.
                    extra=(f.dom!=donor)&(f.y!=2) if (f.y[ix]==2).sum()>=(f.y[ix]!=2).sum() else np.zeros(len(ix),bool)
                    active=ix|extra
                    synthetic,pool,beta=generate(f.x[active],f.y[active],n,seed+1009*donor)
                    stats.append(dict(donor=donor,real_late=int((f.y[ix]==2).sum()),kept=n,pool=pool,beta=beta,extra_real_negative=int(extra.sum())))
                    features.append(synthetic)
                syn=np.concatenate(features)
                values=f.predict(syn,syn[:,3:])
                result=dict(**values,synthetic=syn)
                if verify_only:
                    assert valid(out)
                    with np.load(out) as archive:
                        assert set(archive.files)==set(result)
                        for k,a in result.items():
                            np.testing.assert_array_equal(a,archive[k])
                    verified[f'{ds}/{held}/{seed}']=digest(out)
                else:
                    save(out,result,donors=stats,original_sha256=digest(origin),locks=f.audit_sha)
                print(ds,held,seed,'CASS',len(syn),flush=True)
    if verify_only:
        assert len(verified)==18
        dump(ROOT/'CASS重放核验.json',verified)

if __name__=='__main__':
    with threadpool_limits(1):
        main('--verify' in sys.argv)
