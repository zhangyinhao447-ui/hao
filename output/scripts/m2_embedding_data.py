"""Reconstruct each M2 source fold and embed its measured and generated pairs together."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
M2 = ROOT / "多机床铣削磨损_M2"
REAL = M2 / "one_slice_per_run"
STUDY = M2 / "全量源刀早晚期生成"
ARCHIVE = STUDY / "仅三均值输入第二阶段" / "results"
FIGURES = ROOT / "output" / "M2实验可视化"
DATA = FIGURES / "绘图数据"
SEED = 42
COORD_FILE = DATA / "tSNE逐点坐标.csv.gz"
LABELS = ["早期", "中期", "晚期"]


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_archive(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return np.load(path, allow_pickle=False)


def build_embeddings():
    sys.path.insert(0, str(ROOT / "多机床铣削磨损_M1"))
    from m1_paired_residual_data import coordinates

    DATA.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(REAL / "per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row, np.arange(2784))
    real_data = SimpleNamespace(
        meta=meta, m=np.load(REAL / "force_means.npy", mmap_mode="r"),
        tensor=np.load(ROOT / "多机床铣削磨损_小样本复现" / "M2" / "fluctuation.npy", mmap_mode="r"),
        q=np.load(STUDY / "process_conditions.npy", mmap_mode="r"),
    )
    specs = metadata(M2 / "direction_checked_fusion_v1" / "selected.json")
    options = dict(n_components=2, perplexity=30, learning_rate="auto",
                   max_iter=1000, init="pca", metric="euclidean", method="barnes_hut",
                   angle=0.5, random_state=SEED, n_jobs=1)
    frames, diagnostics = [], {}
    with threadpool_limits(limits=1):
        for held in (4, 5, 6):
            archive = ARCHIVE / f"T{held}.npz"
            original = STUDY / "results" / f"T{held}_wear66.npz"
            info = metadata(archive.with_suffix(".json"))
            digest = metadata(original.with_suffix(".json"))["arrays_sha256"]
            with verified_archive(archive, info["sha256"]) as generated, verified_archive(original, digest) as prior:
                tr, te = generated["tr"], generated["te"]
                np.testing.assert_array_equal(tr, np.flatnonzero(meta.tool != held))
                np.testing.assert_array_equal(te, np.flatnonzero(meta.tool == held))
                spec = specs[str(held)]
                assert spec["base_configs"][0][3] == [3, 10, 1]
                assert spec["sources"] == info["sources"] == sorted(meta.iloc[tr].tool.unique())
                fold = coordinates(real_data, tr, te, spec)
                synth, generated_y = generated[f"x_res3_{SEED}"], generated["fake_y"]
                ids = generated["ids"]
                np.testing.assert_array_equal(meta.stage_code.to_numpy()[ids], np.repeat(generated_y[:, None], 3, axis=1))
                assert np.isin(ids, tr).all() and not np.isin(ids, te).any()
                assert fold.x.shape == (1856, 33) and synth.shape == (len(ids), 33)
                np.testing.assert_allclose(fold.x[np.searchsorted(tr, ids[:, 0])], prior["x_repeat_0"], rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(fold.v[:, 3:], generated["measured_test_core"], rtol=1e-8, atol=1e-8)
                np.testing.assert_array_equal(synth[:, :3], prior[f"x_two_{SEED}"][:, :3])
                np.testing.assert_array_equal(np.bincount(generated_y, minlength=3), info["added"])
                np.testing.assert_array_equal(np.bincount(fold.y, minlength=3), info["source_counts"])
                assert info["added"][1] == 0
                feature = np.vstack([fold.x, synth])
                assert np.isfinite(feature).all()
                rows = pd.DataFrame({
                    "留出刀": f"T{held}",
                    "来源": ["实测"] * len(tr) + ["生成"] * len(synth),
                    "样本": list(meta.iloc[tr].file) + [f"T{held}_res3_s{SEED}_{k:03d}" for k in range(len(synth))],
                    "阶段": np.array(LABELS)[np.r_[fold.y, generated_y]],
                    "参考源刀": np.r_[meta.tool.to_numpy()[tr], meta.tool.to_numpy()[ids[:, 0]]],
                })
                state = {"source_tools": info["sources"], "real_stage_counts": info["source_counts"],
                         "generated_stage_counts": info["added"], "generated_archive_sha256": info["sha256"],
                         "reference_archive_sha256": digest}
                for kind, columns in [("三向力", slice(0, 3)), ("核心", slice(3, 33))]:
                    print(f"T{held} / {kind}: joint t-SNE on {len(feature)} rows", flush=True)
                    model = TSNE(**options)
                    xy = model.fit_transform(np.ascontiguousarray(feature[:, columns], dtype=np.float32))
                    assert xy.shape == (len(rows), 2) and np.isfinite(xy).all()
                    rows[[kind + "_1", kind + "_2"]] = xy
                    state[kind] = {"kl_divergence": float(model.kl_divergence_),
                                   "iterations": int(model.n_iter_) + 1, "learning_rate": float(model.learning_rate_)}
                frames.append(rows)
                diagnostics[str(held)] = state
    pd.concat(frames, ignore_index=True).to_csv(COORD_FILE, index=False, encoding="utf-8-sig",
                                                 compression="gzip", float_format="%.8g")
    record = {"model": "x_res3_42", "sklearn": sklearn.__version__, "tSNE": options,
              "inputs": "Source-standardized global means / balanced Tucker core in each held-out fold, before UDA shifts. "
                        "All real source records and all generated early/late records for seed 42; joint embedding separately per fold and space.",
              "folds": diagnostics}
    (DATA / "tSNE设置.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    build_embeddings()
