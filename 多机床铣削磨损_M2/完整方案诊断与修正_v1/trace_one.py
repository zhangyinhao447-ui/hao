"""Replace one donor or one group of generated features at a time for the sole original mono flip."""
import numpy as np
from threadpoolctl import threadpool_limits
from pair_readout import exp,write_table


def main():
    meta,_,_=exp.data()
    with np.load(exp.OUT/"baseline_T4.npz") as z,np.load(exp.OUT/"F_T4.npz") as f:
        w=float(z["w"]); x=z["source_x"]; v=z["target_x"]; y=z["source_y"]; te=z["te"]; donor=f["donor"]
    with np.load(exp.OUT/"G_T4.npz") as g,np.load(exp.OUT/"H_T4.npz") as h:
        off=g["samples_two_42"]; on=h["samples_mono_42"]
        original=exp.fuse(g["scores_two_42"],w)
    _,keys,_=exp.params(4)
    idx=np.flatnonzero(meta.file.to_numpy()[te]=="M2T4R17C90VB20.h5").item()
    yy=np.r_[y,np.full(len(on),2,dtype=int)]
    rows=[]
    for group,mask in (("none",np.zeros(len(on),bool)),("T5",donor==5),("T6",donor==6),("both",np.ones(len(on),bool))):
        for name,cols in (("all",slice(None)),("global",slice(None,3)),("core",slice(3,None))):
            fake=off.copy()
            fake[mask,cols]=on[mask,cols]
            score=exp.fuse(exp.readout(np.vstack((x,fake)),v,yy,keys),w)
            p=score.argmax(1)
            ids=np.flatnonzero(p!=original.argmax(1))
            rows.append(dict(tool=4,seed=42,swapped_donor=group,feature=name,file=meta.file.iloc[te[idx]],gap01=score[idx,0]-score[idx,1],
                             pred=int(p[idx]),changed_files=len(ids),identifiers="|".join(meta.file.iloc[te[ids]])))
    write_table(rows,"唯一翻转文件的供体与特征交换.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
