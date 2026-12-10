"""Feed sealed MiniRocket margins into the same whole-cutter readout as DFD."""
import argparse
import sys
import time
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '公开源码_三项留刀对比'))
from common import SETS, SEEDS, digest, read, valid
import calibrate_run as previous
from threadpoolctl import threadpool_limits


def run(watch):
    with patch.object(previous, 'ROOT', HERE):
        replay = previous.redirected()
    pending = {(dataset, held, seed) for dataset, tools in SETS.items() for held in tools for seed in SEEDS}
    with threadpool_limits(limits=1):
        while pending:
            for dataset, held, seed in sorted(pending):
                base = HERE / 'unified' / 'MiniRocket' / dataset / f'held_{held}' / str(seed)
                out = HERE / 'calibrated' / dataset / str(held) / f'MiniRocket_{seed}.npz'
                if not valid(base / 'outer.npz'):
                    continue
                if not out.with_suffix('.json').is_file():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    replay('MiniRocket', held, [seed], dataset=dataset)
                sign = read(out.with_suffix('.json'))
                assert sign['result'] == digest(out)
                assert sign['source_lock'] == digest(base / 'source_lock.json')
                assert sign['input_class_scores'] == digest(base / 'outer.npz')
                pending.remove((dataset, held, seed))
            if not watch or not pending:
                break
            time.sleep(10)
    print('Calibrations outstanding:', len(pending), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    run(parser.parse_args().watch)
