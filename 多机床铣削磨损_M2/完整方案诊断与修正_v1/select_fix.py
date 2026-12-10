"""Lock all settings using the two available real source tools for each outer fold."""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from pair_readout import HERE,OUT,exp,old,margins,predict,metrics,anchored_coordinates,mean_offset,sample_weights,write_table


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,mu,tensors=exp.data()
    grid=dict(fraction=[.35,1.],shift=[0,1],power=[0.,.5,1.],rule=["binary","real_gap"],w=exp.GRID_W.tolist())
    protocol=dict(grid=grid, criterion="First mean, then worst direction of (accuracy+macro-F1)/2 on two real source-tool validation sets. Ties prefer smaller power, shift, stronger source anchor, real_gap, smaller w.",
                  fake_weight="Keep late mass constant within each donor; split it equally among its late real and generated records.",
                  monotonicity="coefficient 0.5, normalized margin max(0,0.5*delta - late within-donor four-block out-of-fold wear-estimation MAE/sd)",
                  controls="same endpoints, seeds, counts and training steps for all synthetic arms; early/middle decision from true-source margins; late decision from augmented margins in real-only scale units",
                  inputs="Previous frozen source-selected kernel settings and rank; inner validation is transductive without validation truth at fit; outer truth is used only by scoring scripts.")
    old.write_json(OUT/"protocol.json",protocol)
    choices,allrows={},[]
    for held in (4,5,6):
        spec,keys,rank=exp.params(held)
        donors=sorted(spec["sources"])
        assert held not in donors and len(donors)==2
        rows=[]
        for donor,valid in (donors,donors[::-1]):
            tr=np.flatnonzero(meta.tool==donor); ev=np.flatnonzero(meta.tool==valid)
            y=meta.stage_code.to_numpy()[tr]; dom=meta.tool.to_numpy()[tr]
            f=exp.tensors_for_fold(mu,tensors,tr,ev,y,dom,rank)
            sx,v,state,_,trace=exp.fit_shared(f,y,dom,keys,True)
            for fraction in grid["fraction"]:
                x,tv=(sx,v) if fraction==1 else anchored_coordinates(f,state,fraction)[:2]
                shift=mean_offset(x,tv,y,trace)
                for sh in grid["shift"]:
                    xs=x.copy()
                    xs[:,:3]+=sh*shift[y]
                    for power in grid["power"]:
                        model=margins(xs,tv,y,sample_weights(y,dom,power),keys)
                        for rule in grid["rule"]:
                            for w in grid["w"]:
                                p=predict(model,model,w,rule)
                                m=metrics(meta.stage_code.to_numpy()[ev],p)
                                rows.append(dict(held=held,donor=donor,validation=valid,fraction=fraction,shift=sh,power=power,
                                                 rule=rule,w=w,acc=m["acc"],macro=m["macro"],objective=(m["acc"]+m["macro"])/2))
            print(f"T{held} inner T{donor}->T{valid} done",flush=True)
        allrows.extend(rows)
        fields=list(grid)
        group=pd.DataFrame(rows).groupby(fields,as_index=False).agg(avg=("objective","mean"),worst=("objective","min"))
        group["prefer_gap"]=group.rule=="real_gap"
        best=group.sort_values(["avg","worst","power","shift","fraction","prefer_gap","w"],ascending=[False,False,True,True,True,False,True]).iloc[0]
        choices[str(held)]=dict(fraction=float(best.fraction),shift=int(best["shift"]),power=float(best.power),rule=best.rule,w=float(best.w),
                                source_tools=donors,inner_score=float(best.avg),inner_worst=float(best.worst))
        print(f"T{held} locked {choices[str(held)]}",flush=True)
    write_table(allrows,"源刀双向交叉验证.csv")
    old.write_json(OUT/"locked.json",dict(protocol_hash=old.base.digest(OUT/"protocol.json"),folds=choices))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
