"""Matched transfer of the two historical M2 settings into the locked late-only pipeline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "晚期生成_分类边界修正"))
import boundary as bd
import train as paired
import late_generation as gen

OUT = HERE / "results"
BASES = {"parallel_off": (False, 0.), "serial_off": (True, 0.),
         "parallel_on": (False, .5), "serial_on": (True, .5)}
FIXED = ("fixed_parallel", "fixed_serial")
METHODS = (*BASES, *FIXED)


def no_local_order(net, critic, go, data, inputs, observed, condition, serial):
    """The archived paired/spectral update with only the explicit monotonic hinge omitted."""
    x, spec, u, mu = inputs
    outputs = [paired.normalized_output(net, inputs, torch.randn(len(x), paired.NOISE), data, serial)
               for _ in range(2)]
    balanced = data.balanced
    avg = (outputs[0] + outputs[1]) * .5
    adv = -critic(torch.cat((outputs[0]*balanced, u, mu), dim=1)).mean()
    paired_loss = F.smooth_l1_loss(avg[:, :30], observed[:, :30]) + F.smooth_l1_loss(avg[:, 30:], observed[:, 30:])
    energy = sum(paired.rms_per_sample((p-observed)*balanced) for p in outputs) * .5
    energy -= .5 * paired.rms_per_sample((outputs[0]-outputs[1])*balanced)
    displacement = ((avg-torch.cat((x[:, 3:], spec), dim=1))*balanced).square().sum(1).mean()
    real_joint = torch.cat((mu / np.sqrt(3), observed * balanced), dim=1)
    fake_joint = torch.cat((mu / np.sqrt(3), outputs[0] * balanced), dim=1)
    loss = adv + 3*paired_loss + 2*energy.mean() + .1*gen.moment_term(fake_joint, real_joint) + .1*displacement
    go.zero_grad()
    loss.backward()
    go.step()
    return float(loss.detach())


def replay_first(bank, draw, seed, expected):
    """Retain the fitted first head using the original training function and check its samples."""
    model_class = gen.PairGenerator
    instances = []

    def capture(*args):
        model = model_class(*args)
        instances.append(model)
        return model

    with patch.object(gen, "PairGenerator", capture):
        samples, log = gen.generate(bank, draw, seed, True, .5)
    np.testing.assert_array_equal(samples, expected)
    first = instances[0].global_head.eval().requires_grad_(False)
    return first, log


def compact_heads(bank, draw, seed, first, expected_mu):
    """Train two equally sized local heads with the SAME frozen G1 outputs and real late triplets."""
    local_seed = seed + 101*bank.tool
    scale, limit = [paired.tensor(v) for v in (bank.scale, bank.glimit)]
    coef = paired.tensor(bank.rcoef / bank.wear_sd)
    width = bank.x.shape[1] - 3
    values, logs = {}, {}
    for name in FIXED:
        serial = (name == "fixed_serial")
        # Use identical source intervals, initial weights, and shared noise for the two controls.
        torch.manual_seed(local_seed)
        rng = np.random.default_rng(local_seed)
        head = gen.gan.network(3, width)
        torch.nn.init.zeros_(head[-1].weight)
        torch.nn.init.zeros_(head[-1].bias)
        critic = gen.gan.network(3 + width + draw["cond"].shape[1], 1)
        go = torch.optim.Adam(head.parameters(), lr=.0003, betas=(0., .9))
        co = torch.optim.Adam(critic.parameters(), lr=.0004, betas=(0., .9))

        def output(a, c, z, use_true_link):
            with torch.no_grad():
                mu = a[:, :3] + limit[:3]*first(torch.cat((a, c, z), 1)).tanh()
            # The parallel head sees the same seed and noise and has no access to the G1 output.
            link = mu if use_true_link else a[:, :3] + limit[:3] * z[:, :3].tanh()
            core = a[:, 3:] + limit[3:] * head(link).tanh()
            return torch.cat((mu, core), 1)

        for _ in range(gen.STEPS):
            for _ in range(2):
                a, c, real = bank.training_batch(rng)
                with torch.no_grad():
                    fake = output(a, c, torch.randn(len(a), gen.gan.NOISE), serial)
                dl = gen.gan.critic_loss(critic, real*scale, fake*scale, c)
                co.zero_grad()
                dl.backward()
                co.step()
            critic.requires_grad_(False)
            fake = output(a, c, torch.randn(len(a), gen.gan.NOISE), serial)
            adv = -critic(torch.cat((fake*scale, c), 1)).mean()
            supervised = F.smooth_l1_loss(fake[:, 3:], real[:, 3:])
            moment = gen.moment_term(fake*scale, real*scale)
            displacement = ((fake-a)*scale).square().sum(1).mean()
            delta = c[None, :, 2] - c[:, None, 2]
            valid = (delta >= gen.MIN_SPAN/bank.wear_sd) & (torch.cdist(c[:, :2], c[:, :2]) <= gen.Q_MAX)
            score = fake @ coef
            order = (.5*delta - (score[None, :]-score[:, None]))[valid].relu().mean() if valid.any() else fake.new_zeros(())
            loss = adv + 3*supervised + .1*moment + .1*displacement + .5*order
            go.zero_grad()
            loss.backward()
            go.step()
            critic.requires_grad_(True)
        with torch.no_grad():
            a, c = [paired.tensor(draw[k]) for k in ("wear_x", "cond")]
            z = torch.randn(len(a), gen.gan.NOISE, generator=torch.Generator().manual_seed(local_seed+719))
            fake = output(a, c, z, serial)
        values[name] = fake.numpy().astype(float)
        np.testing.assert_array_equal(values[name][:, :3], expected_mu)
        assert np.isfinite(float(loss.detach())) and np.isfinite(values[name]).all()
        assert np.all(abs(values[name][:, 3:]-draw["wear_x"][:, 3:]) <= bank.glimit[3:]+5e-6)
        logs[name] = dict(tool=bank.tool, parameters=sum(p.numel() for p in head.parameters()),
                          steps=gen.STEPS, critic_steps=gen.STEPS*2, **bank.order_stats(values[name], draw["cond"]))
    return values, logs


def protected_readout(sx, tx, y, keys, w, side, banks, plan, reference, candidate):
    """Fit each method's own source reference and apply identical projection and boundary protection."""
    np.testing.assert_array_equal(reference[:, :3], candidate[:, :3])
    labels = bd.late_y(y, len(reference))
    def fit(cols, fake, key):
        return bd.MarginSVM(np.vstack((sx[:, cols], fake)), labels, keys[key])
    global_head = fit(slice(0, 3), reference[:, :3], 0)
    global_margin = global_head.raw(tx[:, :3])/global_head.scale
    core_head = fit(slice(3, None), reference[:, 3:], 1)
    projected = np.empty_like(candidate[:, 3:])
    for bank in banks:
        mask = plan["donor"] == bank.tool
        projected[mask] = bd.wear_projection(reference[mask, 3:], candidate[mask, 3:],
                                              plan["wear_x"][mask, 3:], bank.glimit[3:], bank.rcoef[3:])
    corrected, step = bd.protect(core_head, reference[:, 3:], projected, len(y))
    final = np.column_stack((reference[:, :3], corrected))
    for bank in banks:
        mask = plan["donor"] == bank.tool
        np.testing.assert_allclose(final[mask] @ bank.rcoef, reference[mask] @ bank.rcoef, rtol=0, atol=3e-7)
    scores = {}
    for tag, ch, units in (("base", core_head, core_head.scale),
                           ("candidate", fit(slice(3, None), candidate[:, 3:], 1), None),
                           ("final", fit(slice(3, None), corrected, 1), core_head.scale)):
        units = ch.scale if units is None else units
        margin = bd.fuse_margins(global_margin, ch.raw(tx[:, 3:])/units, w)
        scores["direct_"+tag] = bd.votes(margin).argmax(1)
        scores["current_"+tag] = bd.decisions(margin, side)
    return final, step, scores


def run_fold(held):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        meta, process = bd.metadata()
        base, _, plan = bd.audit.fold(held)
        tr, te, sx, tx, y = (base[k] for k in ("tr", "te", "source_x", "target_x", "source_y"))
        w = float(base["w"])
        cfg = bd.source_lock(held)
        assert cfg["weight"] == w and not np.intersect1d(tr, te).size
        banks, draws = bd.fold_banks(base, meta, process, held)
        assert {b.tool for b in banks} == set(cfg["sources"]) == {4,5,6}-{held}
        for k in draws[0]:
            np.testing.assert_array_equal(plan[k], np.concatenate([d[k] for d in draws]))
        assert all(np.isin(plan[k], tr).all() for k in ("left", "right"))
        _, keys, _ = bd.local.exp.params(held)
        zero = bd.audit.data(bd.CAL/"results"/f"fit_T{held}_s0.npz")
        np.testing.assert_array_equal(zero["te"], te)
        side = zero["side"]
        spectra = [bd.audit.data(bd.PREV/"results"/f"source_spectrum_T{bank.tool}.npz") for bank in banks]
        triplets = [paired.Triplets(b, s) for b, s in zip(banks, spectra)]
        archives = bd.audit.rec.TRANSFER / "results"
        gpath = archives/f"G_T{held}.npz"
        hpath = archives/f"H_T{held}.npz"
        g, h = (bd.audit.data(path) for path in (gpath, hpath))
        for seed in bd.SEEDS:
            rich_path = bd.PREV/"results"/f"comparison_T{held}_s{seed}.npz"
            main_path = bd.OUT/f"boundary_T{held}_s{seed}.npz"
            rich, main = (bd.audit.data(path) for path in (rich_path, main_path))
            np.testing.assert_array_equal(rich["te"], te)
            np.testing.assert_array_equal(main["side"], side)
            np.testing.assert_array_equal(rich["features_single"], g[f"samples_single_{seed}"])
            np.testing.assert_array_equal(rich["features_mono"], h[f"samples_mono_{seed}"])
            reference = dict(parallel_off=rich["features_single"], serial_off=g[f"samples_two_{seed}"],
                             serial_on=rich["features_mono"])
            ref_parts, candidates, side_parts, logs = [], {k: [] for k in METHODS}, {k: [] for k in METHODS}, []
            for bank, draw, trip in zip(banks, draws, triplets):
                mask = plan["donor"] == bank.tool
                single_order, log = gen.generate(bank, draw, seed, False, .5)
                ref_parts.append(single_order)
                logs.append(dict(arm="parallel_on", part="base", donor=bank.tool, **log))
                first, log = replay_first(bank, draw, seed, reference["serial_on"][mask])
                logs.append(dict(arm="serial_on", part="replay", donor=bank.tool, **log))
                compact, compact_logs = compact_heads(bank, draw, seed, first, reference["serial_on"][mask, :3])
                for name in FIXED:
                    candidates[name].append(compact[name])
                    side_parts[name].append(rich["spec_revised"][mask])
                    logs.append(dict(arm=name, part="compact", **compact_logs[name]))
                for name, (serial, strength) in BASES.items():
                    if name == "serial_on":
                        # Exact candidate used by the current complete method.
                        f, spec = rich["features_revised"][mask], rich["spec_revised"][mask]
                    else:
                        f0 = single_order if name == "parallel_on" else reference[name][mask]
                        scope = nullcontext() if strength else patch.object(paired, "update_generator", no_local_order)
                        with scope:
                            f, spec, _, log = paired.fit_head(trip, draw, f0[:, :3], seed, serial)
                        logs.append(dict(arm=name, part="paired_spectrum", **log))
                    candidates[name].append(f)
                    side_parts[name].append(spec)
            reference["parallel_on"] = np.vstack(ref_parts)
            values = dict(tr=tr, te=te, donor=plan["donor"], left=plan["left"], right=plan["right"],
                          current_real=zero["pred_real"], current_interp=zero["pred_wear"])
            for name in METHODS:
                ref = reference[name] if name in BASES else reference["serial_on"]
                candidate = np.vstack(candidates[name])
                final, step, preds = protected_readout(sx, tx, y, keys, w, side, banks, plan, ref, candidate)
                values.update({f"{key}_{name}": a for key, a in preds.items()})
                values.update({f"{key}_{name}": a for key, a in
                               (("ref", ref), ("candidate", candidate), ("final", final),
                                ("step", step), ("spectrum", np.vstack(side_parts[name])))})
                if name in ("parallel_off", "serial_off", "serial_on"):
                    arm = {"parallel_off": "single", "serial_off": "two", "serial_on": "mono"}[name]
                    orig = h if name == "serial_on" else g
                    np.testing.assert_array_equal(preds["direct_base"], orig[f"pred_{arm}_{seed}"])
                if name == "parallel_off":
                    np.testing.assert_array_equal(preds["current_base"], rich["pred_single"])
                if name == "serial_on":
                    np.testing.assert_array_equal(final, main["features_protected"])
                    np.testing.assert_array_equal(preds["current_final"], bd.decisions(main["margins_protected"], side))
            dest = OUT/f"T{held}_s{seed}.npz"
            inputs = [gpath, hpath, rich_path, main_path, archives/f"baseline_T{held}.npz", archives/f"F_T{held}.npz",
                      bd.CAL/"results"/"locked.json", bd.CAL/"results"/f"fit_T{held}_s0.npz"]
            inputs.extend(bd.PREV/"results"/f"source_spectrum_T{b.tool}.npz" for b in banks)
            info = dict(held=held, seed=seed, source_tools=cfg["sources"], weight=w, late_added=len(plan["donor"]),
                        code=bd.digest(Path(__file__)), inputs={str(p.relative_to(HERE.parent)): bd.digest(p) for p in inputs},
                        training=logs)
            bd.save_arrays(dest, values, info)
            print(f"T{held}, seed {seed}: six matched methods finished and archived predictions verified.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", choices=(4,5,6), type=int)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.fold:
        run_fold(args.fold)
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_fold, (4,5,6)))
