"""Reconstruct conventional time-domain features on the exact archived M2 cut windows."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent
DATA = HERE.parent / "one_slice_per_run"
OLD = WORK / "多机床铣削磨损_小样本复现" / "M2"
sys.path.insert(0, str(WORK / "多机床铣削磨损_M1"))
import prepare_m1_slices as extractor

SIGNALS = ("Fx", "Fy", "Fz", "force_magnitude")
SUMMARIES = ("mean", "std", "rms", "mean_abs", "q05", "median", "q95")
NAMES = [f"{signal}_{summary}" for signal in SIGNALS for summary in SUMMARIES]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_source():
    lock = json.loads((DATA / "prepared.json").read_text(encoding="utf-8"))
    for name in ("per_tool_wear_stage_labels.csv", "force_means.npy", "turnpoints.json"):
        assert digest(DATA / name) == lock["outputs"][name]
    assert digest(Path(extractor.__file__)) == lock["inputs"]["prepare_m1_slices.py"]
    table = pd.read_csv(DATA / "per_tool_wear_stage_labels.csv").sort_values("signal_row").reset_index(drop=True)
    means = np.load(DATA / "force_means.npy")
    np.testing.assert_array_equal(table.signal_row, np.arange(len(table)))
    assert table.machine.eq(2).all() and table.file.is_unique and means.shape == (2784, 3)
    assert table.groupby("tool").size().to_dict() == {4: 928, 5: 928, 6: 928}
    assert (table.stop_sample_exclusive - table.start_sample).eq(extractor.LENGTH).all()
    return table, means


def extract_row(row):
    raw = (extractor.DATA / row.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row.sha256, row.file
    cut = slice(row.start_sample, row.stop_sample_exclusive)
    data = np.stack([extractor.published_vector(raw, field)[cut] for field in extractor.FIELD_NAMES[1:4]])
    x = data.astype(np.float32).astype(np.float64)
    stats, _ = extractor.make_features(x[None])
    return stats[0]


def load_statistics(table, means):
    cache = HERE / "切削力时域特征.npz"
    signature = ":".join(digest(p) for p in (DATA / "prepared.json", Path(extractor.__file__), Path(__file__)))
    array = None
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if stored["signature"].item() == signature:
                array = stored["statistics"].copy()
    if array is None:
        with ThreadPoolExecutor(max_workers=4) as pool:
            array = np.stack(list(pool.map(extract_row, table.itertuples(index=False))))
        assert array.shape == (len(table), len(NAMES)) and np.isfinite(array).all()
        np.testing.assert_array_equal(array[:, [0, 7, 14]], means)
        with NamedTemporaryFile(dir=HERE, suffix=".partial", delete=False) as tmp:
            np.savez_compressed(tmp, statistics=array, names=np.array(NAMES), signature=signature)
        Path(tmp.name).replace(cache)
    assert array.shape == (len(table), len(NAMES)) and np.isfinite(array).all()
    np.testing.assert_array_equal(array[:, [0, 7, 14]], means)
    return array


if __name__ == "__main__":
    metadata, three_means = read_source()
    matrix = load_statistics(metadata, three_means)
    print(f"Verified {matrix.shape[0]} stable cuts, {matrix.shape[1]} features and every archived mean.")
