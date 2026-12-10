"""Build the M2 per-tool stage labels and one stable force slice per machining run."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "多机床铣削磨损_M1"))
import m1_wear_turnpoints as curve
import prepare_m1_slices as prep
import run_m1_baseline as base

TOOLS = (4, 5, 6)
OUT = ROOT / "one_slice_per_run"


def annotate():
    records = pd.read_csv(prep.DATA / "filelist.csv").query("machine == 2").sort_values(["tool", "run"])
    records = records.rename(columns={"filename": "file"}).reset_index(drop=True)
    assert set(records.tool) == set(TOOLS) and records.file.is_unique
    assert not records.duplicated(["tool", "run"]).any()
    assert all(name.startswith("M2T") for name in records.file)
    curves = {}
    for tool, runs in records.groupby("tool"):
        model = curve.fits(runs.cumulated_tool_contact_time, runs.wear)[2]
        low, high = model["vb"]
        assert low < high
        stages = np.digitize(runs.wear, [low, high])
        assert set(stages) == {0, 1, 2}
        records.loc[runs.index, "stage_code"] = stages
        curves[str(tool)] = dict(knot_contact_s=model["knots"], knot_wear_um=[low, high],
                                 stage_counts=np.bincount(stages, minlength=3).tolist())
    records["stage_code"] = records.stage_code.astype(int)
    records["stage"] = records.stage_code.map({0: "早期", 1: "中期", 2: "晚期"})
    return records, curves


def extract(name):
    raw = (prep.DATA / name).read_bytes()
    ts, fx, fy, fz, tm, px, py = (prep.published_vector(raw, field) for field in prep.FIELD_NAMES)
    force = np.column_stack((fx, fy, fz))
    offsets, lo, hi = prep.stable_windows(ts, force, tm, np.column_stack((px, py)))
    audit = dict(stable_start=lo, stable_stop=hi, n_stable_windows=len(offsets),
                 sha256=hashlib.sha256(raw).hexdigest())
    if not len(offsets):
        return audit, None, None
    start = int(offsets[len(offsets) // 2])
    stop = start + prep.LENGTH
    assert 0 <= lo <= start < stop <= hi <= len(force)
    # M1 stored its raw slice in float32 before extracting features in float64.
    packet = force[start:stop].T.astype(np.float32).astype(np.float64)
    stats, tensor = prep.make_features(packet[None])
    means = stats[0, [0, 7, 14]]
    np.testing.assert_allclose(means, packet.mean(axis=1), atol=1e-6, rtol=1e-6)
    audit.update(start_sample=start, stop_sample_exclusive=stop)
    return audit, means, tensor[0]


def prepare():
    OUT.mkdir(exist_ok=True)
    records, curves = annotate()
    provenance = {p.name: base.digest(p) for p in [Path(__file__), Path(prep.__file__),
                  Path(curve.__file__), prep.DATA / "filelist.csv"]}
    ready = OUT / "prepared.json"
    if ready.exists():
        saved = json.loads(ready.read_text(encoding="utf-8"))
        assert provenance == saved["inputs"]
        assert all(base.digest(OUT / name) == digest for name, digest in saved["outputs"].items())
        return
    print(f"Extracting M2 stable slices from {len(records)} files", flush=True)
    audit, means, tensors = [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (info, mean, tensor) in enumerate(pool.map(extract, records.file), start=1):
            if mean is not None:
                info["signal_row"] = len(means)
                means.append(mean)
                tensors.append(tensor)
            audit.append(info)
            if i % 400 == 0:
                print(f"Extracted {i}/{len(records)} files", flush=True)
    table = pd.concat([records, pd.DataFrame(audit)], axis=1)
    table["signal_row"] = table.signal_row.astype("Int64")
    assert table.sha256.is_unique
    assert set(table.loc[table.signal_row.notna(), "tool"]) == set(TOOLS)
    table.to_csv(OUT / "per_tool_wear_stage_labels.csv", index=False, encoding="utf-8-sig")
    base.write_json(OUT / "turnpoints.json", curves)
    np.save(OUT / "force_means.npy", np.stack(means))
    np.save(OUT / "cepstrum.npy", np.stack(tensors))
    names = ["per_tool_wear_stage_labels.csv", "turnpoints.json", "force_means.npy", "cepstrum.npy"]
    base.write_json(ready, dict(inputs=provenance, outputs={n: base.digest(OUT / n) for n in names},
                                manifest_runs=len(table), usable=len(means)))
    print(table.groupby("tool").n_stable_windows.agg(["size", "min", "max"]).to_string(), flush=True)


if __name__ == "__main__":
    prepare()
