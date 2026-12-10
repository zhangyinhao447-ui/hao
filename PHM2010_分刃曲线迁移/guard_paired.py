"""Choose whether to deploy the paired Tucker on each fold from its two source validations."""
from pathlib import Path
import numpy as np
from score import HERE,OLD,TOOLS,load,sha,dump


def lock():
    # Same safeguard as the previously specified trajectory correction: no more
    # than one percentage point lost in either source direction, and positive mean gain.
    base=HERE/'paired_selection';base.mkdir(exist_ok=True)
    for held in TOOLS:
        p=HERE/f'paired/C{held}/lock.json';cv=load(p);opts=[tuple(v) for v in cv['candidates']];idx=opts.index(tuple(cv['selected']))
        assert set(cv['sources'])==set(TOOLS)-{held}
        scores=np.array(cv['source_accuracy']);change=scores[:,idx]-scores[:,0]
        keep=bool(change.min()>=-1. and change.mean()>0.)
        result=dict(sources=cv['sources'],selected='paired' if keep else 'previous',paired_delta=change.tolist(),selection_inputs_only={str(p.relative_to(HERE)):sha(p)},code=sha(Path(__file__)))
        dest=base/f'C{held}.json'
        if dest.exists():assert load(dest)==result
        else:dump(dest,result)
        print(held,result['selected'],change.round(2),flush=True)


if __name__=='__main__':lock()
