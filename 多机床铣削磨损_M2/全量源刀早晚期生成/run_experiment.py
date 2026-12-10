"""Full-source, minority-stage-only M2 experiment. Target truth is scored separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from prepare_conditions import HERE, M2, WORK, prepare
sys.path.insert(0, str(M2))
sys.path.insert(0, str(M2 / "跨刀迁移与无监督域适应"))
import run_m2_validation as archive
from m1_paired_residual_data import base, coordinates
from m2_adaptation import anonymous_order
from class_preserving_adaptation import feature_graph, refine_soft_labels, select_joint_pseudo, bounded_conditional_shift
from svm_score_tools import soft_scores
import wear_gan as gan

OUT = HERE / "results"
PACKED = M2 / "one_slice_per_run"
FLUCTUATION = WORK / "多机床铣削磨损_小样本复现" / "M2" / "fluctuation.npy"
SEEDS = (42, 2026, 3407)
ARMS = ("real", "repeat", "interp", "single", "two", "interp_linear", "two_linear", "two_linear_fixed", "two_noadv")
ADAPTATION = ("source", "uda")
POLICIES = {"wear66": ("natural", "balanced"), "archive65": ("balanced",)}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_arrays(path, values):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def protocol():
    inputs = [PACKED / "prepared.json", PACKED / "per_tool_wear_stage_labels.csv",
              PACKED / "force_means.npy", PACKED / "cepstrum.npy", FLUCTUATION,
              archive.OUT / "selected.json", HERE / "process_conditions.npy",
              Path(__file__), HERE / "prepare_conditions.py", Path(gan.__file__),
              Path(base.__file__), WORK / "多机床铣削磨损_M1" / "m1_wear_turnpoints.py",
              WORK / "多机床铣削磨损_M1" / "m1_paired_residual_data.py",
              WORK / "多机床铣削磨损_M1" / "m1_paired_residual_gan.py",
              WORK / "跨工况基线_Data1" / "class_preserving_adaptation.py"]
    return dict(primary="wear66/natural", seeds=SEEDS, output_methods=ARMS, adaptation=ADAPTATION,
                real_rows="All files from two source tools, one stable 4096-point slice per file.",
                processing="Source-only standardization and fully balanced Tucker for every arm; frozen M2 source-selected SVM configurations and fusion weights.",
                representations={"wear66":"demeaned force, 65 cepstral/RMS channels and relative window means",
                                 "archive65":"65-channel archived force cepstrum including window RMS"},
                real_weights={"natural":"unit SVM weights", "balanced":"archived tool-by-stage cell weights"},
                augmentation="ceil(0.5 * real class count) each for early and late, zero middle; each fake carries the average true-source weight of its class, in both branches.",
                matched_sampling="Two different source tools, same stage, near a third distinct measured reference in process, wear and wear rate. One fixed candidate bank per fold. Fraction 0.2 to 0.8.",
                prior="Source-specific intercept and slope plus two continuous hinge terms versus whole-life line. Fitted wear and log wear rate condition generation. Original stage definitions are held fixed.",
                training=dict(steps=gan.STEPS, critics_per_step=gan.CRITICS, batch_per_minority=gan.PER_STAGE,
                              gp=gan.GP, structure="matched parallel or serial heads, mean and joint critics"),
                supplementary="two_noadv was added after the prespecified arms were evaluated; only the adversarial gradient to the generator is removed. All original arms are rerun for verification.",
                target_access="Only source regime uses no target fitting data. UDA uses anonymous target mean/core for two fixed class-wise shifts from real-only models, shared by every arm. Target labels, VB and time are never model inputs.",
                sha256={str(p.relative_to(WORK)): base.digest(p) for p in inputs})


def project(meta, tr, te, spec, kind, q):
    means = np.load(PACKED / "force_means.npy", mmap_mode="r")
    tensor = np.load(FLUCTUATION if kind == "wear66" else PACKED / "cepstrum.npy", mmap_mode="r")
    if kind == "wear66":
        view = SimpleNamespace(meta=meta, m=means, tensor=tensor, q=q)
        fold = coordinates(view, tr, te, spec)
        return fold.x, fold.v, fold.w
    y = np.full(len(meta), -1, dtype=int)
    y[tr] = meta.iloc[tr].stage_code.to_numpy()
    study = SimpleNamespace(stats=means, tensor=tensor, tool=meta.tool.to_numpy(), y=y)
    weights = base.weights(pd.DataFrame(dict(label=y[tr], rpm=study.tool[tr])))
    m, mv = base.features(study, "statistics", None, tr, te, weights)
    c, cv = base.features(study, "core", tuple(spec["base_configs"][0][3]), tr, te, weights)
    return np.column_stack([m,c]), np.column_stack([mv,cv]).astype(float), weights


def score_heads(real, target, y, weights, keys):
    scores = []
    for cols, key in zip((slice(None, 3), slice(3, None)), keys):
        x = np.ascontiguousarray(real[:, cols])
        v = np.ascontiguousarray(target[:, cols])
        scores.append(base.svm_scores(x, v, y, weights, [key])[key])
    return np.stack(scores)


def adapt_real_only(x, target, y, w, keys, initial):
    """Anonymous transductive access. No wear, file ID, order or true target class."""
    perm = anonymous_order(target[:, :3], target[:, 3:])
    v = target[perm]
    scores = initial[:, perm]
    graph = feature_graph({"flat": {"aligned_real": x[:, :3], "source_fitted":{"real_weights":w}},
                           "core": {"aligned_real": x[:, 3:]}},
                          {"flat": v[:, :3], "core": v[:, 3:]}, .5)
    shift = np.zeros((3, x.shape[1]))
    trace = []
    for round_id, fraction in enumerate((.25, .50), 1):
        soft = soft_scores(scores.mean(axis=0))
        refined = refine_soft_labels(graph, y, soft, mixing=.5, steps=20)
        ids, pseudo, conf = select_joint_pseudo(scores[0], scores[1], refined, fraction)
        if not len(ids):
            break
        offsets = [bounded_conditional_shift(x[:, cols], y, w, v[:, cols], ids, pseudo, conf, .25)
                   for cols in (slice(None,3), slice(3,None))]
        shift = np.column_stack(offsets)
        trace.append(dict(round=round_id, selected=np.bincount(pseudo, minlength=3).tolist(),
                          mean_force_shift_norm=np.linalg.norm(shift[:, :3], axis=1).tolist(),
                          core_shift_norm=np.linalg.norm(shift[:, 3:], axis=1).tolist()))
        if round_id == 1:
            scores = score_heads(x + shift[y], v, y, w, keys)
    return shift, trace


def fixed_draws(bank, numbers, src_tools):
    seed = 20261126 + 10*min(src_tools) + max(src_tools)
    draws = {k: p.draw(numbers, np.random.default_rng(seed)) for k, p in bank.plans.items()}
    n, l = draws["nonlinear"], draws["linear"]
    np.testing.assert_array_equal(n.ref, l.ref)
    np.testing.assert_array_equal(n.fraction, l.fraction)
    for d in draws.values():
        assert np.all(bank.tool[d.left] != bank.tool[d.right])
        assert np.all((d.ref != d.left) & (d.ref != d.right))
        assert np.all(bank.y[d.ref] == bank.y[d.left]) and np.all(bank.y[d.ref] == bank.y[d.right])
        assert set(bank.y[d.ref]) == set(gan.MINORITY)
        assert np.max(np.linalg.norm(bank.q[d.left] - bank.q[d.right], axis=1)) <= 1.5 + 1e-10
    return draws


def train_case(task):
    held, kind, digest = task
    prefix = OUT / f"T{held}_{kind}"
    values_path, info_path = prefix.with_suffix(".npz"), prefix.with_suffix(".json")
    if values_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info["signature"] == digest and info["arrays_sha256"] == base.digest(values_path):
            return str(prefix.name) + " verified cached"
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = pd.read_csv(PACKED / "per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row, np.arange(len(meta)))
    tools = meta.tool.to_numpy()
    tr, te = np.flatnonzero(tools != held), np.flatnonzero(tools == held)
    assert len(tr) == 1856 and len(te) == 928 and not np.intersect1d(tr, te).size
    fit = meta.iloc[tr].reset_index(drop=True)
    y = fit.stage_code.to_numpy(int)
    spec = json.loads((archive.OUT / "selected.json").read_text(encoding="utf-8"))[str(held)]
    assert spec["sources"] == sorted(fit.tool.unique().tolist())
    keys = tuple(tuple(cfg[1:3]) for cfg in (spec["mean_config"], spec["base_configs"][0]))
    q = np.load(HERE / "process_conditions.npy")
    result = dict(tr=tr, te=te)
    diagnostics = {}
    print(f"T{held}/{kind}: projecting from {len(tr)} source files", flush=True)
    x, v, cell_weights = project(meta, tr, te, spec, kind, q)
    wear, curves = gan.wear_coordinates(fit)
    bank = gan.SourceBank(x, fit, q[tr], wear)
    numbers = [(np.count_nonzero(y == s) + 1) // 2 for s in gan.MINORITY]
    draws = fixed_draws(bank, numbers, spec["sources"])
    nonlin, linear = draws["nonlinear"], draws["linear"]
    fake_y = y[nonlin.ref]
    result.update(fake_y=fake_y, fraction=nonlin.fraction, source_y=y, cell_weights=cell_weights)
    for key, d in draws.items():
        result["ids_"+key] = tr[np.column_stack([d.ref, d.left, d.right])]
    fixed = dict(real=np.empty((0, x.shape[1])), repeat=x[nonlin.ref],
                 interp=bank.interpolate(nonlin), interp_linear=bank.interpolate(linear))
    modes = {}
    for policy in POLICIES[kind]:
        weights = cell_weights if policy == "balanced" else np.ones(len(y))
        base_scores = score_heads(x, v, y, weights, keys)
        shift, trace = adapt_real_only(x, v, y, weights, keys, base_scores)
        fake_weights = np.asarray([weights[y == s].mean() for s in range(3)])[fake_y]
        modes[policy] = (weights, fake_weights, shift, base_scores)
        diagnostics[policy] = trace
        result["shift_"+policy] = shift
        result["fake_weights_"+policy] = fake_weights

    def evaluate(arm, fake, run):
        result[f"x_{arm}_{run}"] = fake
        outputs = {}
        for policy, (weights, fake_weights, shift, base_scores) in modes.items():
            yy = np.r_[y, fake_y] if len(fake) else y
            ww = np.r_[weights, fake_weights] if len(fake) else weights
            samples = np.row_stack([x, fake]) if len(fake) else x
            for regime in ADAPTATION:
                if arm == "real" and regime == "source":
                    scores = base_scores
                else:
                    xx = samples + shift[yy] if regime == "uda" else samples
                    scores = score_heads(xx, v, yy, ww, keys)
                outputs[f"s_{policy}_{regime}_{arm}_{run}"] = scores
        result.update(outputs)

    for arm, fake in fixed.items():
        evaluate(arm, fake, 0)
    logs = []
    for seed in SEEDS:
        for arm, matcher, cond, serial in (("single","nonlinear","nonlinear",False),
                                           ("two","nonlinear","nonlinear",True),
                                           ("two_linear","linear","linear",True),
                                           ("two_linear_fixed","nonlinear","linear",True),
                                           ("two_noadv","nonlinear","nonlinear",True)):
            fake, log = gan.generate(bank, matcher, cond, draws[matcher], seed, serial,
                                    adversarial=arm != "two_noadv")
            log.update(arm=arm, seed=seed)
            logs.append(log)
            evaluate(arm, fake, seed)
        print(f"T{held}/{kind}: finished GAN seed {seed}, {time.monotonic()-start:.0f}s", flush=True)
    assert len({log["generator_parameters"] for log in logs}) == 1
    assert len({log["critic_parameters"] for log in logs}) == 1
    save_arrays(values_path, result)
    write_json(info_path, dict(signature=digest, arrays_sha256=base.digest(values_path), test_tool=held,
                               representation=kind, sources=spec["sources"], svm_keys=keys,
                               fusion_weight=spec["weight"], curves=curves, source_counts=np.bincount(y).tolist(),
                               synthetic_counts=np.bincount(fake_y, minlength=3).tolist(),
                               eligible_refs={str(s):int(len(ids)) for s,ids in bank.plans["nonlinear"].eligible.items()},
                               target_shift=diagnostics, training=logs))
    return prefix.name + " complete"


def limited_case(task):
    with threadpool_limits(limits=1):
        return train_case(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tool", type=int, choices=(4, 5, 6))
    parser.add_argument("--basis", choices=tuple(POLICIES))
    args = parser.parse_args()
    prepare()
    OUT.mkdir(exist_ok=True)
    doc = protocol()
    digest = sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    write_json(OUT / "protocol.json", dict(signature=digest, **doc))
    jobs = [(held, kind, digest) for kind in POLICIES for held in (4, 5, 6)
            if (args.tool is None or held == args.tool) and (args.basis is None or kind == args.basis)]
    if args.workers == 1:
        for job in jobs:
            print(limited_case(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for job in as_completed([pool.submit(limited_case, task) for task in jobs]):
                print(job.result(), flush=True)


if __name__ == "__main__":
    main()
