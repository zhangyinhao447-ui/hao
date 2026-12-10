"""Shared paths and integrity checks for the paired M2 experiment."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
CAL = M2 / "T5早中期误判_仅晚期校正"
WAVE = M2 / "晚期实测与生成特征重构"
PRIOR = WAVE / "生成质量归因"
for folder in (CAL, WAVE, PRIOR):
    sys.path.insert(0, str(folder))
import audit
import reconstruct as rec
import local_reference as local

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEEDS = audit.SEEDS
ARMS = ("real", "wear", "single", "mono", "mu_only", "parallel", "revised")


def metadata():
    meta = pd.read_csv(rec.M2/"one_slice_per_run"/"per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row,np.arange(len(meta)))
    return meta, np.load(rec.M2/"全量源刀早晚期生成"/"process_conditions.npy")


def write_table(name, records):
    pd.DataFrame(records).to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.10g")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_arrays(path, values, info):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)
    info = dict(info, sha256=digest(path))
    side = path.with_suffix(".json")
    tmp = side.with_suffix(".partial.json")
    tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(side)
