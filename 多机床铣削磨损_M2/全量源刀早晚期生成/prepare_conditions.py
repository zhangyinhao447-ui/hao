"""Extract path position and feed at the archived stable slice of each M2 run."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
WORK = M2.parent
sys.path.insert(0, str(WORK / "多机床铣削磨损_M1"))
from m1_paired_residual_data import prep, process_condition


def prepare():
    labels = pd.read_csv(M2 / "one_slice_per_run" / "per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(labels.signal_row, np.arange(len(labels)))
    previous = np.load(WORK / "多机床铣削磨损_小样本复现" / "M2" / "conditions.npy")
    finite = np.isfinite(previous).all(axis=1)
    path = HERE / "process_conditions.npy"
    if path.exists():
        result = np.load(path)
    else:
        def read(row):
            return process_condition(prep.DATA / row.file, int(row.start_sample), int(row.stop_sample_exclusive))

        with ThreadPoolExecutor(max_workers=4) as pool:
            result = np.asarray(list(pool.map(read, labels.itertuples(index=False))))
        np.testing.assert_allclose(result[finite], previous[finite], rtol=0, atol=1e-10)
        assert result.shape == (len(labels), 2) and np.isfinite(result).all()
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, result)
        tmp.replace(path)
    assert result.shape == previous.shape and np.isfinite(result).all()
    np.testing.assert_allclose(result[finite], previous[finite], rtol=0, atol=1e-10)
    return result


if __name__ == "__main__":
    values = prepare()
    print(f"Verified path position and feed for {len(values)} distinct M2 runs.", flush=True)
