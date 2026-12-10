"""Run the exact earlier whole-cutter readout, redirecting only its I/O to this experiment."""
import argparse
import inspect
import sys
import time
from threadpoolctl import threadpool_limits
from common import PUBLIC, ROOT, SETS, SEEDS, digest, read, valid

sys.path.insert(0,str(PUBLIC))
import cached_calibration as reference

def redirected():
    source=inspect.getsource(reference.replay)
    for old,new in [("base = ROOT/'unified'/","base = NEW/'unified'/"),
                    ("file = ROOT/'calibrated'/","file = NEW/'calibrated'/")]:
        assert source.count(old)==1
        source=source.replace(old,new)
    ctx=dict(vars(reference),NEW=ROOT)
    exec(compile(source,str(PUBLIC/'cached_calibration.py'),'exec'),ctx)
    return ctx['replay']

def main(watch):
    replay=redirected()
    pending={(m,ds,h,s) for m in ['Flore','DFD'] for ds,tools in SETS.items()
             for h in tools for s in SEEDS}
    while pending:
        done=set()
        for m,ds,h,s in sorted(pending):
            folder=ROOT/'calibrated'/ds/str(h)
            p=folder/f'{m}_{s}.npz'
            if p.is_file() and p.with_suffix('.json').is_file():
                assert read(p.with_suffix('.json'))['result']==digest(p)
                done.add((m,ds,h,s))
                continue
            base=ROOT/'unified'/m/ds/f'held_{h}'/str(s)
            if valid(base/'outer.npz') and (base/'source_lock.json').is_file():
                folder.mkdir(parents=True,exist_ok=True)
                replay(m,h,[s],dataset=ds)
                done.add((m,ds,h,s))
        pending-=done
        if not watch or not pending:
            break
        time.sleep(12)
    print('Remaining calibration runs',len(pending),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--watch',action='store_true')
    with threadpool_limits(limits=1):
        main(p.parse_args().watch)
