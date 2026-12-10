"""Refit the real-only M2 Tucker branch and its matched unprojected control."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
REPLICATION = M2.parent / "多机床铣削磨损_小样本复现"
sys.path.insert(0, str(REPLICATION))
import run_replication as exp

REFERENCE = REPLICATION / "M2"
BASELINE = M2 / "传统基线"
SHOTS = (8, 16, 32)
DRAWS = (42, 2026, 3407)
TOOLS = (4, 5, 6)
ARMS = ("means", "tucker_only", "flat_only", "means_flat", "means_tucker")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def fitted_view(data, tr, ev, cfg, row, rules):
    fit, main, aux, support = exp.old.real_fit(data, tr, ev, cfg, row)
    assert len(fit.x) == len(tr)
    votes = exp.dg.donor_votes(support, fit.v[:, 3:])
    pred, admitted, _ = exp.dg.Evidence(main, aux, votes).predict(rules)
    assert not ((pred != main.argmax(1)) & ~admitted).any()
    return main, aux.argmax(1), pred, admitted, fit.x.shape[1] - 3


def fit_one(task):
    held, shots, draw, signature, previous = task
    dest = HERE / "folds" / f"T{held}_k{shots}_s{draw}.npz"
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                assert saved["pred"].shape == (5, 928) and saved["arms"].tolist() == list(ARMS)
                return dest.stem
    data, manifest, raw_cep = exp.data_io.load(2)
    tr, ev, _ = exp.split(data, manifest, shots, draw, held)
    source = data.meta.iloc[tr].reset_index(drop=True)
    donors = sorted(map(int, source.tool.unique()))
    assert set(donors) == set(TOOLS) - {held} and len(tr) == 6*shots and len(ev) == 928
    with threadpool_limits(limits=1):
        cfg = exp.rank_search.select_parameters(source, data.m[tr], raw_cep[tr], held, donors, [])
        row = dict(held=held, shots=shots, sample_seed=draw, **exp.real_selection(data, tr, cfg))
        rules, gate_log = exp.choose_gate(data, tr, cfg, row)
        # This changes the low-rank representation only. Recalibrate the fusion thresholds
        # on the same sampled source tools because the auxiliary confidence and votes change.
        opt = row["choices"]["state"]
        flat_row = {**row, "choices": {"state": {**opt, "energy": None}}}
        flat_rules, flat_log = exp.choose_gate(data, tr, cfg, flat_row)
        main, aux, fused, admit, dim = fitted_view(data, tr, ev, cfg, row, rules)
        second_main, flat_aux, flat_fused, flat_admit, flat_dim = fitted_view(data, tr, ev, cfg, flat_row, flat_rules)
        np.testing.assert_array_equal(main, second_main)
    assert flat_dim == 3*66*8 and dim == int(np.prod(cfg["base_configs"][0][3]))
    primary = main.argmax(1)
    # Both archives are accessed only after producing every test prediction.
    with np.load(BASELINE / "folds" / dest.name, allow_pickle=False) as classic:
        np.testing.assert_array_equal(tr, classic["tr"])
        np.testing.assert_array_equal(ev, classic["ev"])
        np.testing.assert_array_equal(primary, classic["pred"][classic["arms"].tolist().index("original_svm")])
    with np.load(REFERENCE / "fits" / previous / dest.name, allow_pickle=False) as prior:
        saved = json.loads(prior["selection"].item())
        assert json.loads(json.dumps(cfg)) == saved["config"]
        assert json.loads(json.dumps(row)) == saved["row"]
        np.testing.assert_array_equal(tr, prior["tr"])
        np.testing.assert_array_equal(ev, prior["ev"])
        np.testing.assert_allclose(main, prior["main_scores"], rtol=1e-10, atol=1e-10)
        for i in range(prior["pred"].shape[0]):
            np.testing.assert_array_equal(primary, prior["pred"][i, 0])
            np.testing.assert_array_equal(fused, prior["pred"][i, 1])
            np.testing.assert_array_equal(aux, prior["aux"][i, 0])
            np.testing.assert_array_equal(admit, prior["admitted"][i, 0])
    info = dict(rank=cfg["base_configs"][0][3], core_dimension=dim, full_dimension=flat_dim,
                config=cfg, choices=row, gate_tucker=gate_log, gate_flat=flat_log)
    with NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as tmp:
        np.savez_compressed(tmp, signature=signature, arms=np.array(ARMS), tr=tr, ev=ev,
                            pred=np.array([primary, aux, flat_aux, flat_fused, fused], dtype=np.int8),
                            admitted_tucker=admit, admitted_flat=flat_admit,
                            selection=json.dumps(info, ensure_ascii=False))
    Path(tmp.name).replace(dest)
    return dest.stem


def run(workers):
    exp.data_io.prepare(2)
    meta, draws, _ = exp.data_io.load(2)
    cols = ["signal_row", "file", "tool", "run", "stage_code"]
    pd.testing.assert_frame_equal(meta.meta.iloc[draws.signal_row][cols].reset_index(drop=True), draws[cols])
    assert meta.tensor.shape == (2784,3,66,8) and meta.m.shape == (2784,3)
    old = read_json(REFERENCE / "protocol.json")
    previous = old.pop("signature")
    assert previous == exp.old.digest(old)
    modules = (exp, exp.rank_search, exp.state, exp.sparse, exp.old, exp.dg, exp.gate)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    doc = dict(tools=TOOLS, shots=SHOTS, draws=DRAWS, arms=ARMS, source_sample_count="6 * shots",
               features="One archived 4,096-point stable slice per file; signed three-axis mean force and "
                        "centered 3 x 66 x 8 fluctuation tensor (7 local windows + 1 full window).",
               selection="Source-only bidirectional validation inside each actual sample budget. "
                         "Refit the archived rank, C/gamma, state and main readouts and directional fusion gates.",
               flat_control="Use StateTensors.readouts(None) on the same tensor. Share the source-selected kernel "
                            "and weighting hyperparameters with Tucker, recompute feature scales and source neighbors, "
                            "and reselect the directional fusion thresholds on the two sampled sources.",
               aggregation="27 folds; equal weights over held physical tool, shots and real draw. "
                           "Each file is evaluated 9 times across conditions. No synthetic training observations.",
               upstream=previous, baseline_protocol=fingerprint(BASELINE/"protocol.json"),
               feature_manifest=fingerprint(REFERENCE/"features.json"),
               implementation={p.name:fingerprint(p) for p in paths})
    signature = exp.old.digest(doc)
    (HERE/"folds").mkdir(exist_ok=True)
    (HERE/"protocol.json").write_text(json.dumps({**doc, "signature":signature}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    tasks = [(*key, signature, previous) for key in product(TOOLS, SHOTS, DRAWS)]
    with ProcessPoolExecutor(max_workers=workers, initializer=exp.state_run.prior.setup) as pool:
        jobs = [pool.submit(fit_one, task) for task in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            print(f"{i}/{len(jobs)} {job.result()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
