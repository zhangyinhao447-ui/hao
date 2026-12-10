"""Choose one fitted mapping from source-supported warp distortion before reading predictions."""
import json
from pathlib import Path
import numpy as np
from common_phm import HERE,prior,split
import m1_wear_turnpoints as curve


def compression_floor(src):
    widths=[]; resampled=[]
    for tool,g in src.groupby("tool"):
        g=g.sort_values("run")
        y=g.stage_code.to_numpy()
        widths.append(np.bincount(y,minlength=3)/len(g))
        t,w=g.run.to_numpy(),g.wear.to_numpy()
        for omit in np.array_split(np.arange(len(g)),10)[1:-1]:
            keep=np.ones(len(g),bool);keep[omit]=False
            bounds=curve.fits(t[keep],w[keep])[2]["vb"]
            resampled.append(np.bincount(np.digitize(w,bounds),minlength=3)/len(g))
    widths=np.stack(widths)
    smallest=np.minimum(np.min(resampled,axis=0),widths.min(0))
    return smallest*widths.min(0)/widths.max(0),widths,smallest


def choose(held,track):
    # This phase opens neither target truth nor saved scores, predictions or metrics.
    tr,te,src,*_=split(held)
    floor,widths,smallest=compression_floor(src)
    first=HERE/f"revised/{track}/C{held}"
    second=HERE/f"consensus/{track}/C{held}"
    primary=json.loads((first/"trace.json").read_text(encoding="utf8")).get("full")
    backup=json.loads((second/"trace.json").read_text(encoding="utf8"))
    examined=[]
    selected="anchored"
    if primary is not None:
        for name,desc in (("registered",primary),("boundary_calibrated",backup)):
            spans=np.diff(np.r_[0.,desc["bounds"],1.])
            okay=bool((spans>=floor).all())
            examined.append(dict(candidate=name,observed_rank_fractions=spans.tolist(),supported=okay))
            if okay:
                selected=name
                break
    root=HERE/f"safe/{track}/C{held}"
    root.mkdir(parents=True,exist_ok=True)
    lock=dict(sources=sorted(int(d) for d in src.tool.unique()),source_widths=widths.tolist(),
              source_jackknife_min=smallest.tolist(),allowed_min=floor.tolist(),examined=examined,
              selected=selected,code=prior.sha(Path(__file__)),
              primary_trace_sha256=prior.sha(first/"trace.json"),backup_trace_sha256=prior.sha(second/"trace.json"))
    prior.dump(root/"lock.json",lock)
    return root,first,second,selected,te


def materialize(roots):
    for root,first,second,selected,te in roots:
        chosen=second if selected=="boundary_calibrated" else first
        key="anchored" if selected=="anchored" else "full"
        cache=chosen/"pred.npz"
        manifest=json.loads((chosen/"complete.json").read_text(encoding="utf8"))
        assert prior.sha(cache)==manifest["outputs"]["pred.npz"]
        with np.load(cache) as z:
            np.testing.assert_array_equal(z["test"],te)
            out={"full_"+str(s):z[key+"_"+str(s)] for s in ("real",*prior.four.SEEDS)}
        np.savez_compressed(root/"pred.npz",test=te,**out)
        prior.dump(root/"receipt.json",dict(selected=selected,input=cache.relative_to(HERE).as_posix(),
                   source_prediction_sha256=prior.sha(cache),sha256=prior.sha(root/"pred.npz")))
        print(root.relative_to(HERE),selected,flush=True)


if __name__=="__main__":
    # Freeze all six locks, then resolve cached results for their single chosen map.
    materialize([choose(t,track) for t in prior.TOOLS for track in ("force","seven")])
