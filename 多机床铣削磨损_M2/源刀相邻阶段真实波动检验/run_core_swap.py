"""M2 first-step feasibility test. The archived outer test rows are never materialized."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
CACHE = M2.parent / "多机床铣削磨损_小样本复现" / "M2"
sys.path.insert(0, str(M2 / "辅助分支纯插值"))
import run_interpolation as base
from run_interpolation import exp, uda

FIXED_SPEC = {
    "config": {"base_configs": [["fusion", 1., 1., [3, 10, 1], 0.]], "mean_candidate": 0},
    "choices": {"main": {}, "choices": {"state": {"energy": .6, "power": 1., "aux": [0., "sum"]}}},
    "gate_tucker": {"routes": []},
}
BANDS = ("both_weak", "one_or_both_weak", "matched")


def inputs(key):
    held, k, seed = key
    manifest = pd.read_csv(CACHE / "sample_manifest.csv")
    meta = manifest.loc[(manifest.tool != held) & (manifest.sample_seed == seed) &
                        (manifest.draw_order <= k)].sort_values("signal_row").reset_index(drop=True)
    cells = meta.groupby(["tool", "stage_code"]).size()
    assert len(cells) == 6 and cells.eq(k).all() and meta.file.is_unique
    ids = meta.signal_row.to_numpy()
    tag = base.prior.tag(key)
    with np.load(base.prior.PARENT / "folds" / (tag + ".npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(ids, z["tr"])
        spec = json.loads(z["selection"].item())
    assert set(spec["config"]["sources"]) == set(meta.tool)
    source_archive = json.loads((base.prior.HERE / "source_folds" / (tag + ".json")).read_text(encoding="utf-8"))
    np.testing.assert_array_equal(ids, source_archive["source_rows"])
    def take(path):
        value = np.load(path, mmap_mode="r", allow_pickle=False)[ids]
        assert np.isfinite(value).all()
        return value
    data = SimpleNamespace(meta=meta, m=take(M2 / "one_slice_per_run" / "force_means.npy"),
                           q=take(CACHE / "conditions.npy"), tensor=take(CACHE / "fluctuation.npy"))
    return data, spec, source_archive


def fixed_scores(x, y, v):
    model = uda.mean_readout.CoreSVM(np.asarray(x, dtype=np.float64), y, np.ones(len(y)), 1., 1.)
    return np.tanh(exp.sparse.decode(exp.sparse.pairwise(model, v), "sum"))


def fixed_mean(m, y, v):
    scale = StandardScaler().fit(m)
    return fixed_scores(scale.transform(m), y, scale.transform(v))


def rank_and_gap(scores):
    rank = np.argsort(-scores, axis=1, kind="stable")
    ix = np.arange(len(scores))
    return rank[:, :2], scores[ix, rank[:, 0]] - scores[ix, rank[:, 1]]


def confidence_calibration(source):
    # Stage-stratified contiguous half-runs, out-of-fold even at k=8.
    y = source.y
    front = []
    for s in range(3):
        ix = np.flatnonzero(y == s)
        front.extend(ix[np.argsort(source.run[ix], kind="stable")][:len(ix) // 2])
    front = np.isin(np.arange(len(y)), front)
    oof = {name: np.full((len(y), 3), np.nan) for name in ("fixed", "archived")}
    for mask in (front, ~front):
        tr, ev = np.flatnonzero(mask), np.flatnonzero(~mask)
        oof["fixed"][ev] = fixed_mean(source.mean[tr], y[tr], source.mean[ev])
        part = replace(source, mean=source.mean[tr], core=source.core[tr], y=y[tr],
                       run=source.run[tr], tool=source.tool[tr], weights=source.weights[tr])
        oof["archived"][ev] = uda.mean_scores(part, part.mean, source.mean[ev], base.EMPTY, base.EMPTY, np.empty(0))
    assert all(np.isfinite(z).all() for z in oof.values())
    return {name: np.quantile(rank_and_gap(z)[1], .25) for name, z in oof.items()}


def distances(data, tr, ev):
    q, m = data.q[tr], data.m[tr].astype(np.float64)
    floors = exp.state.data_features.Q_FLOORS
    qmax = exp.state.data_features.Q_MATCH
    qs = np.maximum(np.quantile(q, .75, axis=0) - np.quantile(q, .25, axis=0),
                    [floors[0], floors[1] * np.median(q[:, 1])])
    ms = StandardScaler().fit(m).scale_
    def within(qv, mv):
        return cdist(qv / qs, qv / qs), cdist(mv / ms, mv / ms) / np.sqrt(3.)
    dq, dm = within(q, m)
    y = data.meta.stage_code.to_numpy()[tr]
    refs = []
    for s in range(3):
        same = (y[:, None] == s) & (y[None, :] == s)
        refs.append(dm[np.triu(same & (dq <= qmax), k=1)])
    cap = np.median([np.median(x) for x in refs]) if all(len(x) for x in refs) else np.nan
    vq, vm = within(data.q[ev], data.m[ev].astype(np.float64))
    return vq, vm, qmax, cap, [len(x) for x in refs]


def assign(ok, cost):
    """Unmatched dummy costs dominate all real distances combined, giving maximum cardinality first."""
    n = len(ok)
    penalty = 2. * (n + 1)
    matrix = np.column_stack([np.where(ok, cost, 2. * penalty), np.full((n, n), penalty)])
    a, b = linear_sum_assignment(matrix)
    use = b < ok.shape[1]
    a, b = a[use], b[use]
    assert ok[a, b].all() and len(np.unique(b)) == len(b)
    return a, b


def fitted_view(batch, geom, decision):
    back = batch.restore
    view = SimpleNamespace(main=geom.main[back], aux=decision.aux[back], votes=geom.votes[:, back],
                           pred=decision.pred[0], rules=batch.source.rules)
    evidence = exp.dg.Evidence(view.main, view.aux, view.votes)
    replay, admitted, _ = evidence.predict(view.rules)
    np.testing.assert_array_equal(replay, view.pred)
    scores = evidence.scores
    reasons = []
    for i, (main, proposed) in enumerate(zip(scores.primary, scores.proposed)):
        if main == proposed:
            reasons.append("agree")
            continue
        rule = view.rules[(main, proposed)]
        failed = []
        if proposed != scores.runner[i]:
            failed.append("not_runner")
        if not rule.enabled:
            failed.append("disabled_route")
        else:
            for flag, name in ((scores.gap[i] > rule.main_gap, "main_gap"),
                               (scores.confidence[i] < rule.aux_gap, "aux_gap"),
                               (scores.support[i] < rule.vote, "vote"),
                               (evidence.donor_min[i] < rule.donor_min, "donor_min")):
                if flag:
                    failed.append(name)
        assert admitted[i] == (not failed)
        reasons.append("+".join(failed) if failed else ("changed" if replay[i] != main else "combined_margin"))
    view.reasons = reasons
    return view


def check_swapped_replay(source, core, geom, view):
    # Explicit score/vote recomputation on swapped numeric cores with their original means.
    order = np.arange(len(core))[::-1]
    model = uda.mean_readout.CoreSVM(geom.real_core, source.y, source.weights, *source.kernel)
    aux = np.tanh(exp.sparse.decode(exp.sparse.pairwise(model, core[order]), source.decoder))
    voters = exp.gate.RealCoreSupport(SimpleNamespace(x=np.column_stack([source.mean, geom.real_core]),
                                          y=source.y, tool=source.tool), (0., source.decoder))
    votes = exp.dg.donor_votes(voters, core[order])
    np.testing.assert_allclose(aux, view.aux[order], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(votes, view.votes[:, order])
    p1 = exp.dg.Evidence(view.main, aux, votes).predict(view.rules)
    p2 = exp.dg.Evidence(view.main, view.aux[order], view.votes[:, order]).predict(view.rules)
    for a, b in zip(p1, p2):
        np.testing.assert_array_equal(a, b)


def pair_results(lo, hi, stage, fixed_core, views):
    # Columns of each returned array follow physical files [lower stage, upper stage].
    ix = np.array([lo, hi])
    y = np.array([stage, stage + 1])
    def margin(scores):
        return scores[np.arange(2), y] - scores[np.arange(2), y[::-1]]
    def contrast(scores):
        m0, m1 = margin(scores[ix]), margin(scores[ix[::-1]])
        return float((m0 - m1).mean())
    result = {"fixed_delta": contrast(fixed_core)}
    for name, view in views.items():
        reverse = ix[::-1]
        p0, allowed0, w0 = exp.dg.Evidence(view.main[ix], view.aux[ix], view.votes[:, ix]).predict(view.rules)
        p1, allowed1, w1 = exp.dg.Evidence(view.main[ix], view.aux[reverse], view.votes[:, reverse]).predict(view.rules)
        np.testing.assert_array_equal(p0, view.pred[ix])
        fused0 = (1. - w0[:, None]) * view.main[ix] + w0[:, None] * view.aux[ix]
        fused1 = (1. - w1[:, None]) * view.main[ix] + w1[:, None] * view.aux[reverse]
        result.update({name + "_delta": contrast(view.aux),
                       name + "_fused_delta": float((margin(fused0) - margin(fused1)).mean())})
        for i, side in enumerate(("lo", "hi")):
            result[f"{name}_{side}_gate"] = view.reasons[ix[i]]
            for label, value in (("main", view.main[ix].argmax(1)), ("original", p0), ("swapped", p1),
                                 ("aux_original", view.aux[ix].argmax(1)), ("aux_swapped", view.aux[reverse].argmax(1)),
                                 ("allowed_original", allowed0), ("allowed_swapped", allowed1)):
                result[f"{name}_{side}_{label}"] = int(value[i])
    return result


def test_direction(data, tr, ev, spec, key):
    held, k, seed = key
    _, _, source, mean, core = base.project(data, tr, ev, spec)
    batch = base.Batch(source, mean, core)
    start = batch.geometry(source.mean, np.zeros((3, core.shape[1])))
    direct = batch.readout(start)
    adapted_geom, adapted, _ = batch.adjust(start, direct, None)
    views = dict(direct=fitted_view(batch, start, direct), adapt=fitted_view(batch, adapted_geom, adapted))
    if key == base.prior.KEYS[0]:
        for geom, view in ((start, views["direct"]), (adapted_geom, views["adapt"])):
            check_swapped_replay(source, core, geom, view)
    _, _, fixed, _, v = base.project(data, tr, ev, FIXED_SPEC)
    fixed_core = fixed_scores(fixed.core, fixed.y, v)
    selectors = {"fixed": fixed_mean(source.mean, source.y, mean), "archived": views["direct"].main}
    cuts = confidence_calibration(source)
    vq, vm, qmax, cap, refs = distances(data, tr, ev)
    # Only now access validation labels and endpoint identities for matching and scoring.
    valid = data.meta.iloc[ev].reset_index(drop=True)
    y = valid.stage_code.to_numpy()
    tag = dict(held=held, shots=k, seed=seed, fitting=int(source.tool[0]), validating=int(valid.tool.iat[0]))
    assert len({held, tag["fitting"], tag["validating"]}) == 3
    audit, pairs, lookup = [], [], {}
    for selector, scores in selectors.items():
        top, gap = rank_and_gap(scores)
        for s in (0, 1):
            left, right = np.flatnonzero(y == s), np.flatnonzero(y == s + 1)
            rect = np.ix_(left, right)
            q_ok, m_ok = vq[rect] <= qmax, vm[rect] <= cap
            relevant = (np.sort(top, axis=1) == [s, s + 1]).all(1)
            weak = relevant & (gap <= cuts[selector])
            a_weak, b_weak = weak[left, None], weak[right]
            physical = q_ok & m_ok
            costs = vq[rect] / qmax + vm[rect] / cap if np.isfinite(cap) and cap > 0 else vq[rect] / qmax
            for band, condition in zip(BANDS, (a_weak & b_weak, a_weak | b_weak, True)):
                ok = physical & condition
                a, b = assign(ok, costs)
                group = dict(**tag, selector=selector, boundary=s, band=band)
                audit.append(dict(**group, total_possible=len(left)*len(right), condition_ok=int(q_ok.sum()),
                                  means_ok=int(m_ok.sum()), physical_edges=int(physical.sum()),
                                  weak_lo=int(weak[left].sum()), weak_hi=int(weak[right].sum()),
                                  eligible_edges=int(ok.sum()), pairs=len(a), q_cap=qmax, mean_cap=cap,
                                  gap_cap=cuts[selector], source_refs_early=refs[0], source_refs_middle=refs[1],
                                  source_refs_late=refs[2]))
                for i, j in zip(left[a], right[b]):
                    if (i, j) not in lookup:
                        lookup[i, j] = pair_results(i, j, s, fixed_core, views)
                    pairs.append(dict(**group, row_lo=valid.signal_row.iat[i], row_hi=valid.signal_row.iat[j],
                                      file_lo=valid.file.iat[i], file_hi=valid.file.iat[j], dq=vq[i, j], dm=vm[i, j],
                                      gap_lo=gap[i], gap_hi=gap[j], **lookup[i, j]))
    overall = []
    for name, v in views.items():
        main = v.main.argmax(1)
        overall.append(dict(**tag, model=name, n=len(y), mean_errors=int((main != y).sum()),
                            fused_errors=int((v.pred != y).sum()), fixes=int(((main != y) & (v.pred == y)).sum()),
                            harms=int(((main == y) & (v.pred != y)).sum())))
    return pairs, audit, overall, {n: v.pred for n, v in views.items()}


def fold(key):
    with threadpool_limits(limits=1):
        data, spec, archive = inputs(key)
        p, a, o, checks = [], [], [], []
        predictions = {name: np.full(len(data.meta), -1, dtype=int) for name in ("direct", "adapt")}
        tools = sorted(data.meta.tool.unique())
        for donor in tools:
            inside = data.meta.tool.to_numpy() == donor
            pairs, audit, overall, out = test_direction(data, np.flatnonzero(inside), np.flatnonzero(~inside), spec, key)
            p.extend(pairs)
            a.extend(audit)
            o.extend(overall)
            for name in out:
                predictions[name][~inside] = out[name]
        val_meta = data.meta[["tool", "run", "stage_code"]].rename(columns={"tool":"rpm", "run":"record", "stage_code":"label"})
        for name, candidate in (("direct", "identity__none"), ("adapt", "identity__conditional")):
            pred = predictions[name]
            assert (pred >= 0).all()
            scores = base.prior.block_score(np.eye(3)[pred], np.arange(len(pred)), val_meta, tools)
            ref = next(row for row in archive["source_scores"] if row["candidate"] == candidate)
            max_err = max(abs(scores[k] - ref[k]) for k in scores)
            assert max_err < 1e-12, (key, name, scores, ref)
            checks.append(dict(held=key[0], shots=key[1], seed=key[2], model=name,
                               max_archive_difference=max_err, **scores))
    return p, a, o, checks


def run(workers):
    output = [[], [], [], []]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(fold, base.prior.KEYS), 1):
            for accumulated, rows in zip(output, result):
                accumulated.extend(rows)
            if i % 3 == 0:
                print(f"{i}/{len(base.prior.KEYS)} source splits verified", flush=True)
    for rows, filename in zip(output, ("逐文件配对.csv", "匹配覆盖.csv", "完整源刀互验.csv", "历史评分核对.csv")):
        pd.DataFrame(rows).to_csv(HERE / filename, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
