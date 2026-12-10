"""Re-fit the two real and two augmented SVM heads per fold without passing any target truth."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pair_readout import HERE,OUT,exp,gen,old,verified,margins,votes


def protected_decision(real_margins,augmented_scores,weight,rule):
    """The late decision uses all training data; earlier stages use the real-source reference."""
    score=exp.fuse(augmented_scores,weight)
    pred=score.argmax(axis=1)
    r=exp.fuse(real_margins.raw/real_margins.scale,weight)
    if rule=="real_gap":
        side=votes(r)[:,:2].argmax(axis=1)
    elif rule=="binary":
        side=(r[:,0]<0).astype(int)
    else:
        raise ValueError(rule)
    return np.where(pred==2,2,side)


def main():
    cv=pd.read_csv(HERE/"源刀双向交叉验证.csv")
    for held in (4,5,6):
        bp=exp.OUT/f"baseline_T{held}.npz"
        base=verified(bp)
        with np.load(bp) as z:
            x,v,y,te,tr,w=z["source_x"],z["target_x"],z["source_y"],z["te"],z["tr"],float(z["w"])
            e=z["scores_E"]
        # Select only between the two predeclared real-only rules, holding the entire original backbone fixed.
        rows=cv[(cv.held==held)&(cv.fraction==1)&(cv["shift"]==0)&(cv.power==0)&np.isclose(cv.w,w)]
        assert len(rows)==4 and set(rows.donor)==set(base["sources"]) and set(rows.validation)==set(base["sources"])
        sensitivity=rows.groupby("rule").objective
        rule=max(("real_gap","binary"),key=lambda s:(sensitivity.mean()[s],sensitivity.min()[s],s=="real_gap"))
        _,keys,_=exp.params(held)
        r=margins(x,v,y,np.ones(len(y)),keys)
        np.testing.assert_allclose(votes(r.raw/r.scale),e,atol=1e-5)
        values=dict(tr=tr,te=te,real_normalized=r.raw/r.scale,reference_scores=e)
        values["pred_real"]=protected_decision(r,e,w,rule)
        sha=dict(E=base["sha256"],cv=old.base.digest(HERE/"源刀双向交叉验证.csv"))
        def refit(tag,fake,archive_scores):
            yy=np.r_[y,np.full(len(fake),2,dtype=int)]
            scores=exp.readout(np.vstack((x,fake)),v,yy,keys)
            np.testing.assert_allclose(scores,archive_scores,atol=1e-6)
            p=protected_decision(r,scores,w,rule)
            assert np.array_equal(p==2,exp.fuse(scores,w).argmax(1)==2)
            values["scores_"+tag]=scores
            values["pred_"+tag]=p
        for group,names in (("F",("wear",)),("G",("single","two")),("H",("mono",))):
            path=exp.OUT/f"{group}_T{held}.npz"
            sha[group]=verified(path)["sha256"]
            with np.load(path) as bank:
                for name in names:
                    tags=[name] if group=="F" else [f"{name}_{s}" for s in gen.SEEDS]
                    for tag in tags:
                        refit(tag,bank["samples_"+tag],bank["scores_"+tag])
        out=OUT/f"boundary_T{held}.npz"
        old.save_arrays(out,values)
        old.write_json(out.with_suffix(".json"),dict(sha256=old.base.digest(out),fold=held,dependencies=sha,rule=rule,
                       weight=w,source_validation=sensitivity.mean().to_dict(),source_tools=base["sources"]))
        print(f"T{held} refitted and matched archive scores; source rule={rule}",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
