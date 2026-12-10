"""Exercise the M2 calibration adapter on PHM and check every source-validation grid."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from primary import ROOT, incumbent, write_json, digest
from m2_inputs import M2Model


def check(held):
    dest=ROOT/'reference'/f'phm_{held}'/'selection'
    dest.mkdir(parents=True,exist_ok=True)
    original=incumbent.Incumbent(held)
    model=M2Model.__new__(M2Model)
    model.__dict__.update(original.__dict__)
    model.generated=dest
    model.calibration_dir=dest/'calibration'
    incumbent.ce.OLD=model.calibration_dir
    model.calibrate()
    assert model.config==original.config and model.route==original.route
    assert list(model.setting)==list(original.setting) and model.pair_gain==original.pair_gain
    assert (model.prior_type,model.wear_gain)==(original.prior_type,original.wear_gain)
    calibration=json.loads((dest/'upstream_lock.json').read_text(encoding='utf8'))
    for name,path in [('paired_cv',original.generated),('crossing_cv',original.transition),('wear_cv',original.previous)]:
        expected=json.loads((path/'lock.json').read_text(encoding='utf8'))['source_accuracy']
        np.testing.assert_array_equal(calibration[name],expected,err_msg=name)
    write_json(dest/'verified.json',dict(held=held,source_validation_tables_equal=True,route=model.route,
        selected_paired=model.setting,selected_crossing=model.pair_gain,selected_wear=[model.prior_type,model.wear_gain],
        calibration_implementation=digest(ROOT/'m2_inputs.py'),reference_check=digest(Path(__file__))))
    print('All PHM source decisions and pair/crossing/wear validation predictions matched',held,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=[1,4,6])
    n=p.parse_args().held
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        check(n)
