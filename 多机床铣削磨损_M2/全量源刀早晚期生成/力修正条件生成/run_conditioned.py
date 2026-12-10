"""Paired M2 replication. Training writes feature arrays and blind branch scores only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_experiment as old
import conditional_gan as conditional

OUT = HERE / "results"
SETTINGS = (("natural", "uda"), ("natural", "source"), ("balanced", "uda"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol():
    previous = read(old.OUT / "protocol.json")
    actual = old.protocol()
    assert previous["signature"] == sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return dict(source_protocol=previous["signature"], basis="wear66", primary="natural/uda",
                settings=SETTINGS, seeds=old.SEEDS, augmentation="ceil(real early / 2), ceil(real late / 2)",
                ridge=conditional.PROJECTION_RIDGE, linked_share=conditional.CORE_LINK_SHARE,
                force_huber=conditional.FORCE_LOSS_WEIGHT, steps=old.gan.STEPS,
                critic_updates_per_step=old.gan.CRITICS, batch_per_stage=old.gan.PER_STAGE,
                training="Original two critics, optimizers and loss plus clipped reference force Huber. New parallel and serial use identical source endpoint directions, capacity, budgets and random streams.",
                comparison="Recompute interpolation, original single and original two. Also train a matched new parallel control. Exchange or remove only the force innovation with fixed new serial weights and noise; keep actual generated means for the main SVM.",
                inputs={p.name:old.base.digest(p) for p in (Path(__file__), Path(conditional.__file__))})


def train(held, signature):
    start = time.monotonic()
    raw, report = OUT / f"T{held}.npz", OUT / f"T{held}.json"
    if report.is_file() and raw.is_file():
        info = read(report)
        if info["signature"] == signature and info["sha256"] == old.base.digest(raw):
            return f"T{held} verified"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    srcfile = old.OUT / f"T{held}_wear66.npz"
    previous = read(srcfile.with_suffix(".json"))
    assert previous["arrays_sha256"] == old.base.digest(srcfile)
    assert previous["signature"] == read(old.OUT / "protocol.json")["signature"]
    spec = read(old.archive.OUT / "selected.json")[str(held)]
    meta = pd.read_csv(old.PACKED / "per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row, np.arange(len(meta)))
    tools = meta.tool.to_numpy()
    tr, te = np.flatnonzero(tools != held), np.flatnonzero(tools == held)
    assert len(tr) == 1856 and len(te) == 928 and spec["sources"] == sorted(np.unique(tools[tr]))
    fit = meta.iloc[tr].reset_index(drop=True)
    y = fit.stage_code.to_numpy(int)
    q = np.load(old.HERE / "process_conditions.npy")
    x, target, cell_weights = old.project(meta, tr, te, spec, "wear66", q)
    wear, _ = old.gan.wear_coordinates(fit)
    bank = old.gan.SourceBank(x, fit, q[tr], wear)
    count = [(np.count_nonzero(y == stage)+1)//2 for stage in old.gan.MINORITY]
    draw = old.fixed_draws(bank, count, spec["sources"])["nonlinear"]
    fake_y = y[draw.ref]
    ids = tr[np.column_stack((draw.ref,draw.left,draw.right))]
    stored = dict(tr=tr, te=te, fake_y=fake_y, ids=ids, fraction=draw.fraction)
    keys = tuple(tuple(cfg[1:3]) for cfg in (spec["mean_config"], spec["base_configs"][0]))
    logs = []
    max_score_error = 0.
    max_sample_error = 0.
    with np.load(srcfile) as archived:
        for expected, measured in (("tr",tr), ("te",te), ("source_y",y), ("cell_weights",cell_weights),
                                    ("ids_nonlinear",ids), ("fraction",draw.fraction), ("fake_y",fake_y)):
            np.testing.assert_array_equal(measured, archived[expected])
        policies = {}
        for policy in ("natural","balanced"):
            weights = cell_weights if policy == "balanced" else np.ones(len(y))
            initial = old.score_heads(x, target, y, weights, keys)
            shift, _ = old.adapt_real_only(x, target, y, weights, keys, initial)
            np.testing.assert_allclose(shift, archived["shift_"+policy], atol=1e-12, rtol=0)
            added = np.array([weights[y==s].mean() for s in range(3)])[fake_y]
            np.testing.assert_array_equal(added, archived["fake_weights_"+policy])
            policies[policy] = (shift, weights, added)

        def evaluate(arm, seed, extra, compare=False):
            nonlocal max_score_error, max_sample_error
            name = f"{arm}_{seed}"
            assert np.isfinite(extra).all()
            stored["x_"+name] = extra
            joined = np.vstack((x,extra))
            labels = np.r_[y,fake_y] if len(extra) else y
            if compare:
                a = archived["x_"+name]
                np.testing.assert_allclose(extra,a,atol=2e-6,rtol=0)
                max_sample_error = max(max_sample_error, float(np.max(np.abs(extra-a), initial=0.)))
            for policy, mode in SETTINGS:
                shift, weights, added = policies[policy]
                w = np.r_[weights,added] if len(extra) else weights
                xx = joined + shift[labels] if mode == "uda" else joined
                scores = old.score_heads(xx,target,labels,w,keys)
                assert scores.shape == (2,928,3) and np.isfinite(scores).all()
                key = f"s_{policy}_{mode}_{name}"
                stored[key] = scores
                if compare:
                    a = archived[key]
                    np.testing.assert_allclose(scores,a,atol=2e-6,rtol=0)
                    max_score_error = max(max_score_error, float(np.max(np.abs(scores-a))))

        anchor = bank.interpolate(draw)
        evaluate("real", 0, np.empty((0,x.shape[1])), True)
        evaluate("interp", 0, anchor, True)
        limit = bank.limit[fake_y]
        perm = conditional.exchange_within_stage(fake_y).numpy()
        for seed in old.SEEDS:
            for arm, serial in (("single",False),("two",True)):
                fake, run = old.gan.generate(bank,"nonlinear","nonlinear",draw,seed,serial)
                evaluate(arm,seed,fake,True)
                log = conditional.diagnostics(fake,anchor,limit,perm)
                log.update(arm=arm, seed=seed, exchanged_core_rms=run["shuffled_link_core_rms"],
                           generator_parameters=run["generator_parameters"], critic_parameters=run["critic_parameters"])
                logs.append(log)
            for serial in (False,True):
                outputs, log = conditional.generate(bank,draw,seed,serial)
                name = "new_two" if serial else "new_single"
                logs.append(dict(arm=name,seed=seed,**log))
                for arm, fake in outputs.items():
                    evaluate(arm,seed,fake)
                if serial:
                    for policy, mode in SETTINGS:
                        prefix = f"s_{policy}_{mode}_"
                        main = stored[prefix+f"new_two_{seed}"][0]
                        for intervention in ("cut","exchange"):
                            np.testing.assert_array_equal(main,stored[prefix+f"{intervention}_{seed}"][0])
            print(f"T{held} seed {seed} finished ({time.monotonic()-start:.0f}s)",flush=True)
    assert {v["generator_parameters"] for v in logs} == {11313}
    assert {v["critic_parameters"] for v in logs} == {8082}
    old.save_arrays(raw,stored)
    old.write_json(report, dict(signature=signature,sha256=old.base.digest(raw), held=held,sources=spec["sources"],
                                fusion_weight=spec["weight"],source_counts=np.bincount(y).tolist(),
                                generated_counts=np.bincount(fake_y,minlength=3).tolist(),logs=logs,
                                reference_test=conditional.reference_test(bank,draw),max_sample_error=max_sample_error,
                                max_score_error=max_score_error))
    return f"T{held} complete"


def run_one(held, signature):
    with threadpool_limits(limits=1):
        return train(held,signature)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3, choices=(1,2,3))
    args = parser.parse_args()
    old.prepare()
    OUT.mkdir(exist_ok=True)
    config = protocol()
    signature = sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    old.write_json(OUT / "protocol.json", dict(signature=signature,**config))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_one, held,signature) for held in (4,5,6)]
        for job in as_completed(jobs):
            print(job.result(),flush=True)


if __name__ == "__main__":
    main()
