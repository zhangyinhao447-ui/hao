"""Laplacian score and batch hexagonal SOM, Assafo & Langendoerfer (2024)."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score


def standard(x, other):
    avg, sd = x.mean(0), x.std(0)
    # Constant detail means of undecimated wavelets are zero up to roundoff.
    keep = sd > np.maximum(1e-10, abs(avg)*1e-8)
    return (x[:,keep]-avg[keep])/sd[keep], (other[:,keep]-avg[keep])/sd[keep]


def ranking(x):
    k = int(np.ceil(np.log(len(x))))
    distances, nn = NearestNeighbors(n_neighbors=k+1).fit(x).kneighbors(x)
    distances, nn = distances[:,1:], nn[:,1:]
    heat = np.exp(-(distances/np.maximum(np.median(distances),1e-7))**2)
    graph = csr_matrix((heat.ravel(),(np.repeat(np.arange(len(x)),k),nn.ravel())),
                       shape=(len(x),len(x)))
    graph = graph.maximum(graph.T)
    d = np.asarray(graph.sum(1))
    xc = x-(x*d).sum(0)/d.sum()
    denom = (d*xc**2).sum(0)
    ls = 1.-(xc*(graph@xc)).sum(0)/np.maximum(denom,1e-10)
    corr = abs(np.corrcoef(x.T))
    keep = []
    for j in np.argsort(ls,kind='stable'):
        if not keep or np.max(corr[keep,j]) < .9:
            keep.append(j)
    return keep


def predict_map(x,y,t,seed,epochs):
    rng = np.random.default_rng(seed)
    n = len(x)
    eig = np.linalg.eigvalsh(x.T@x/n)[::-1]
    # Vesanto map size with side ratio from the two largest covariance eigenvalues.
    ratio = np.sqrt(eig[0]/max(eig[1] if len(eig)>1 else eig[0],1e-6))
    num = 5*np.sqrt(n)
    ny=max(2,round(np.sqrt(num/ratio)))
    nx=max(2,round(num/ny))
    yy,xx=np.indices((ny,nx))
    xy=np.column_stack([(xx+.5*(yy%2)).ravel(),(yy*np.sqrt(3)/2).ravel()])
    dist2 = cdist(xy,xy,'sqeuclidean').astype('f')
    nodes = np.ascontiguousarray(x[rng.choice(n,len(xy),replace=False)],dtype='f')
    x=np.ascontiguousarray(x,dtype='f')
    for radius in np.geomspace(max(nx,ny)/2.,.5,epochs):
        closest=np.argmax(2*x@nodes.T-(nodes*nodes).sum(1),axis=1)
        hits=np.bincount(closest,minlength=len(nodes))
        sums=np.zeros_like(nodes)
        np.add.at(sums,closest,x)
        kernel=np.exp(-dist2/(2*radius**2))
        denom=(kernel@hits.astype('f'))[:,None]
        nodes=np.where(denom>1.e-12,(kernel@sums)/np.maximum(denom,1.e-12),nodes)
    d=cdist(nodes,x,'sqeuclidean')
    closest=d.argmin(0)
    hits=np.bincount(closest,minlength=len(nodes))
    k=int(np.ceil(np.log(n)))
    prob=np.zeros((len(nodes),3))
    for j,nhit in enumerate(hits):
        near=np.argsort(d[j],kind='stable')
        votes=np.bincount(y[closest==j],minlength=3)
        count=k
        if nhit<=np.median(hits) or (votes==votes.max()).sum()>1:
            while count<=n:
                votes=np.bincount(y[near[:count]],minlength=3)
                if (votes==votes.max()).sum()==1:
                    break
                count+=1
        prob[j]=votes/votes.sum()
    return prob[cdist(t,nodes,'sqeuclidean').argmin(1)]


def fit(x,y,dom,t,seed,cfg,device):
    trials=[]
    for donor in (0,1):
        train=(dom==donor)
        a,b=standard(x[train].astype(float),x[~train].astype(float))
        ids=ranking(a)
        cache={}
        for k in cfg['candidate_k']:
            count=min(k,len(ids))
            if count not in cache:
                cols=ids[:count]
                p=predict_map(a[:,cols],y[train],b[:,cols],seed,cfg['epochs']).argmax(1)
                cache[count]=f1_score(y[~train],p,average='macro',labels=[0,1,2],zero_division=0)
        trials.append([cache[min(k,len(ids))] for k in cfg['candidate_k']])
    best=cfg['candidate_k'][np.mean(trials,axis=0).argmax()]
    a,b=standard(x.astype(float),t.astype(float))
    cols=ranking(a)[:best]
    p=predict_map(a[:,cols],y,b[:,cols],seed,cfg['epochs'])
    return p,dict(source_validation=trials,selected_count=len(cols),epochs=cfg['epochs'])
