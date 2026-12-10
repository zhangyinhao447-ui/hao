"""Fix one decision mechanism at a time on unchanged archived predictions and generated records."""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from pair_readout import HERE,OUT,exp,old,gen,margins,votes,sample_weights,metrics,write_table
from run_augmentation import fold_banks
from monotone import train


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,_,_=exp.data()
    process=np.load(old.HERE/"process_conditions.npy")
    rows,gradient=[],[]
    for held in (4,5,6):
        with np.load(exp.OUT/f"baseline_T{held}.npz") as z,np.load(exp.OUT/f"F_T{held}.npz") as f:
            x,v,y,tr,te,w=z["source_x"],z["target_x"],z["source_y"],z["tr"],z["te"],float(z["w"])
            domain=meta.tool.to_numpy()[tr]
            donor=f["donor"]
            if held==4:
                banks,draws=fold_banks(z,meta,process,held)
            base=z["pred_E"]
        truth=meta.stage_code.to_numpy()[te]
        _,keys,_=exp.params(held)
        real=margins(x,v,y,np.ones(len(y)),keys)
        rscore=votes(exp.fuse(real.raw/real.scale,w))
        yy=np.r_[y,np.full(len(donor),2,dtype=int)]
        weights=sample_weights(y,domain,0.,donor)
        with np.load(exp.OUT/f"H_T{held}.npz") as z:
            for seed in gen.SEEDS:
                fake=z[f"samples_mono_{seed}"]
                data=np.vstack((x,fake))
                unweighted=margins(data,v,yy,np.ones(len(yy)),keys)
                weighted=margins(data,v,yy,weights,keys)
                assert np.allclose(real.raw[:,:,0],unweighted.raw[:,:,0],atol=1e-8)
                for mass,model in ((False,unweighted),(True,weighted)):
                    augscore=votes(exp.fuse(model.raw/model.scale,w))
                    p=augscore.argmax(1)
                    for guard in (False,True):
                        pred=p.copy()
                        if guard:
                            pred[p!=2]=rscore[p!=2,:2].argmax(1)
                        if not mass and not guard:
                            np.testing.assert_array_equal(pred,z[f"pred_mono_{seed}"])
                        rows.append(dict(held=held,seed=seed,mass=mass,guard=guard,
                                         corrected=int(((base!=truth)&(pred==truth)).sum()),
                                         introduced=int(((base==truth)&(pred!=truth)).sum()),**metrics(truth,pred)))
        if held==4:
            with np.load(exp.OUT/"G_T4.npz") as g,np.load(exp.OUT/"H_T4.npz") as h:
                for coef,expected in ((0.,g["samples_two_42"]),(.5,h["samples_mono_42"])):
                    for bank,draw in zip(banks,draws):
                        values,stats=train(bank,draw,42,False,coef)
                        error=float(abs(values-expected[donor==bank.tool]).max())
                        np.testing.assert_allclose(values,expected[donor==bank.tool],rtol=0,atol=1e-6)
                        gradient.append(dict(held=held,seed=42,source=bank.tool,coef=coef,max_feature_replay_error=error,**stats))
                        print(f"Original replay T{held} source {bank.tool} lambda {coef} error {error:g}",flush=True)
        print(f"T{held} unchanged-bank controls done",flush=True)
    write_table(rows,"原H合成样本固定的分类器消融.csv")
    write_table(gradient,"原单调损失训练梯度复现.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
