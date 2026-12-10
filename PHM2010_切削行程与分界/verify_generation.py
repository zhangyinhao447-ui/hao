"""Retrain the unchanged late-only generator, preserving the historical experiment directory."""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from threadpoolctl import threadpool_limits

from incumbent import ARCHIVE, HERE
from observations import digest
from run_travel import export
import verify_transition as upstream


def check(held):
    folder = HERE/'generation_replay'
    folder.mkdir(exist_ok=True)
    reports = []
    def keep_local(path,result):
        assert Path(path)==ARCHIVE/'verification'/f'C{held}.json'
        reports.append(result)
    with patch.object(upstream.prior,'dump',keep_local):
        upstream.check(held)
    assert len(reports)==1
    result = reports[0]
    count = {1:109,4:143,6:129}[held]
    assert result['checks']['real']['regenerated_late']==0
    assert all(result['checks'][k]['regenerated_late']==count and result['checks'][k]['identical']
               for k in ('42','2026','3407'))
    result.update(driver=digest(Path(__file__)),generated={
        str(s):digest(ARCHIVE/'paired'/f'C{held}'/f'features_{s}.npz') for s in (42,2026,3407)})
    export(folder,f'C{held}.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=(1,4,6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        check(args.held)
