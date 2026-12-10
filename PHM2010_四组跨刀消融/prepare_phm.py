"""Prepare PHM 2010 public labelled cutters for the existing M2 four-arm experiment."""
import binascii
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / "数据集"
RAW = DATA / "PHM10/data/train"
ZIP = DATA / "PHM10_train.zip"
CACHE = HERE / "prepared"
TOOLS = (1, 4, 6)
sys.path.insert(0, str(WORK / "多机床铣削磨损_M1"))
import m1_wear_turnpoints as turnpoints
import prepare_m1_slices as prep


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_verified(path, members):
    raw = path.read_bytes()
    member = members[path.relative_to(DATA).as_posix()]
    if len(raw) != member.file_size or binascii.crc32(raw) != member.CRC:
        raise ValueError(f"Mismatch between extracted file and ZIP: {path}")
    return raw, f"{member.CRC:08x}"


def read_packet(job):
    path, members = job
    raw, crc = read_verified(path, members)
    if len(raw.split(b"\n", 1)[0].split(b",")) != 7:
        raise ValueError(f"Expected 7 signal columns in {path}")
    force = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 2], dtype=np.float64).to_numpy().T
    if not np.isfinite(force).all():
        raise ValueError(f"Nonfinite force channel in {path}")
    n = force.shape[1]
    frame, guard, width = 1024, 128, 8192
    nframe = n // frame
    blocks = force[:, :frame*nframe].reshape(3, nframe, frame)
    energy = np.sqrt(np.sum(np.mean(blocks**2, axis=2), axis=0))
    envelope = median_filter(energy, size=5, mode="nearest")
    reference = float(np.quantile(envelope, .90))
    engaged = envelope >= .5 * reference
    edges = np.diff(np.r_[0, engaged, 0].astype(np.int8))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    j = int(np.argmax(stops - starts))
    lo, hi = int(starts[j] * frame), int(stops[j] * frame)
    if hi - lo < width + 2 * guard or reference <= 0:
        raise ValueError(f"Insufficient sustained force signal in {path}: {lo}, {hi}")
    start = (lo + hi - width) // 2
    stop = start + width
    buffered = force[:, start-guard:stop+guard]
    filtered = resample_poly(buffered, 1, 2, axis=1, padtype="line")
    wave = np.asarray(filtered[:, guard//2:(guard+width)//2], dtype=np.float32)
    assert wave.shape == (3, 4096) and lo <= start-guard < stop+guard <= hi
    return dict(raw_samples=n, segment_lo_50k=lo, segment_hi_50k=hi,
                start_50k=start, stop_exclusive_50k=stop, archive_crc32=crc,
                engagement_p90=reference, sha256=hashlib.sha256(raw).hexdigest()), wave


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        members = {i.filename:i for i in archive.infolist() if i.filename.endswith(".csv")}
    file_index = hashlib.sha256("\n".join(f"{k} {v.file_size} {v.CRC}" for k,v in sorted(members.items())).encode()).hexdigest()
    code = {p.name:sha(p) for p in (Path(__file__), Path(turnpoints.__file__), Path(prep.__file__))}
    ready = CACHE / "inputs.json"
    if ready.exists():
        info = json.loads(ready.read_text(encoding="utf-8"))
        if info["code"] == code and info["archive_index"] == file_index and all(sha(CACHE/k) == v for k,v in info["outputs"].items()):
            print("Prepared arrays verified.", flush=True)
            return
    tables, paths, curves, label_crc = [], [], {}, {}
    for tool in TOOLS:
        folder = RAW / f"c{tool}"
        label = folder / f"c{tool}_wear.csv"
        raw, label_crc[str(tool)] = read_verified(label, members)
        f = pd.read_csv(io.BytesIO(raw))
        assert list(f.columns) == ["cut","flute_1","flute_2","flute_3"] and np.isfinite(f).all().all()
        np.testing.assert_array_equal(f.cut, np.arange(1,316))
        f = f.rename(columns={"cut":"run"})
        f["tool"] = tool
        f["wear"] = f[["flute_1","flute_2","flute_3"]].mean(axis=1)
        model = turnpoints.fits(f.run, f.wear)[2]
        knots = model["vb"]
        assert knots[0] < knots[1]
        f["stage_code"] = np.digitize(f.wear, knots)
        curves[str(tool)] = dict(cut_knots=model["knots"], wear_knots_um=knots,
                                 counts=np.bincount(f.stage_code, minlength=3).tolist())
        expected = [folder / f"c{tool}/c_{tool}_{r:03d}.csv" for r in f.run]
        assert set(expected) == set((folder/f"c{tool}").glob("*.csv"))
        f["file"] = [p.relative_to(DATA).as_posix() for p in expected]
        paths.extend(expected)
        tables.append(f)
    assert len(members) == len(paths) + len(TOOLS)
    print("Cut-stage labels:", curves, flush=True)
    meta = pd.concat(tables, ignore_index=True)
    meta["signal_row"] = np.arange(len(meta))
    waves = np.empty((len(meta), 3, 4096), np.float32)
    audit = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (record, wave) in enumerate(pool.map(read_packet, ((p,members) for p in paths))):
            waves[i] = wave
            audit.append(record)
            if (i+1) % 100 == 0:
                print(f"Verified and extracted {i+1}/{len(paths)} cuts", flush=True)
    meta = pd.concat([meta, pd.DataFrame(audit)], axis=1)
    assert meta.file.is_unique and not meta.duplicated(["tool","run"]).any()
    # The archive has the same recording for C4 cuts 1 and 2. Both belong to the
    # same physical cutter, so they are always on the same side of the outer split.
    assert meta.groupby("sha256").tool.nunique().max() == 1
    meta["within_tool_duplicate_wave"] = meta.duplicated("sha256",keep=False)
    print("Within-tool identical recordings:", meta.loc[meta.within_tool_duplicate_wave,"file"].tolist(), flush=True)
    meta.to_csv(CACHE/"cuts.csv",index=False,encoding="utf-8-sig")
    dump(CACHE/"turnpoints.json", curves)
    np.save(CACHE/"waves.npy", waves)
    mu = np.empty((len(meta),3), np.float32)
    fluct = np.empty((len(meta),3,66,8), np.float32)
    legacy = np.empty((len(meta),3,65,8), np.float32)
    for lo in range(0,len(meta),32):
        sl = slice(lo,lo+32)
        data = waves[sl].astype(np.float64)
        stats, legacy[sl] = prep.make_features(data)
        center = data.mean(axis=-1,keepdims=True)
        mu[sl] = center[:,:,0]
        np.testing.assert_allclose(mu[sl],stats[:,[0,7,14]],rtol=1e-6,atol=1e-6)
        residual = data - center
        short = np.lib.stride_tricks.sliding_window_view(residual, prep.N_SHORT, axis=-1)[...,::prep.STEP,:]
        desc = np.concatenate((prep.cepstral_rows(short),prep.cepstral_rows(residual)[:,:,None,:]),axis=2)
        relative = np.concatenate((short.mean(-1),np.zeros_like(center)),axis=2)
        fluct[sl] = np.concatenate((desc.swapaxes(2,3),relative[:,:,None,:]),axis=2)
    assert np.isfinite(fluct).all() and (fluct[:,:,-1,-1] == 0).all()
    np.save(CACHE/"means.npy", mu)
    np.save(CACHE/"fluctuation.npy", fluct)
    np.save(CACHE/"calibration_cepstrum.npy", legacy)
    outputs = ["cuts.csv","turnpoints.json","waves.npy","means.npy","fluctuation.npy","calibration_cepstrum.npy"]
    dump(ready, dict(code=code, archive=ZIP.name, archive_index=file_index, label_crc32=label_crc,
                     outputs={k:sha(CACHE/k) for k in outputs}, n_cuts=len(meta), original_hz=50000,
                     feature_hz=25000, window_s=4096/25000, window_rule="longest region at >= 0.5 times 90th percentile of 5-block median-smoothed 3-axis RMS; 1024-point blocks; centered 8192 raw samples with 128-sample filter guards"))
    print(f"Finished {len(meta)} verified feature pairs.",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        prepare()
