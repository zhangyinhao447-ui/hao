"""Compare conventional real-only M2 classifiers under the archived leave-one-tool-out splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from force_statistics import DATA, HERE, NAMES, OLD, WORK, digest, load_statistics, read_source

sys.path.insert(0, str(WORK / "多机床铣削磨损_M1" / "三均值原分类器成对增强"))
from mean_data import source_selection, sparse


TOOLS = (4, 5, 6)
SHOTS = (8, 16, 32)
DRAWS = (42, 2026, 3407)
VIEWS = ("means", "stats28")
GRIDS = {
    "logit": [{"C": c} for c in (1., .1, 10.)],
    "lda": [{"shrinkage": s} for s in ("auto", .1, .5)],
    "knn": [dict(n_neighbors=k, weights=w) for k, w in product((3, 5, 1, 9), ("uniform", "distance"))],
    "linear_svm": [{"C": c} for c in (1., .1, 10.)],
    "rbf_svm": [dict(C=c, gamma_multiplier=g) for c, g in product((1., 10., 100.), (1., .25, 4.))],
    "rf": [{"min_samples_leaf": n} for n in (1, 2, 4)],
}
ARMS = ["middle_only", "original_svm"] + [f"{v}_{m}" for v in VIEWS for m in GRIDS]
MAIN_METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "early_recall", "mid_recall",
                "late_recall", "early_to_mid", "mid_to_early")
CELL_NAMES = tuple(f"n_{a}{b}" for a, b in product(range(3), repeat=2))


def estimator(method, params, dim):
    if method == "rf":
        return RandomForestClassifier(n_estimators=160, max_features="sqrt", random_state=42, n_jobs=1, **params)
    if method == "logit":
        model = LogisticRegression(solver="lbfgs", max_iter=2000, **params)
    elif method == "lda":
        model = LinearDiscriminantAnalysis(solver="lsqr", **params)
    elif method == "knn":
        model = KNeighborsClassifier(algorithm="brute", n_jobs=1, **params)
    elif method == "linear_svm":
        model = SVC(kernel="linear", **params)
    else:
        assert method == "rbf_svm"
        model = SVC(kernel="rbf", C=params["C"], gamma=params["gamma_multiplier"] / dim)
    return make_pipeline(StandardScaler(), model)


def counts(y, pred):
    return np.bincount(y.astype(int) * 3 + pred.astype(int), minlength=9).reshape(3, 3)


def metrics(cm):
    hit = cm.diagonal()
    support = cm.sum(axis=1)
    recall = hit / support
    f1 = (2 * hit / (support + cm.sum(axis=0))).mean()
    values = [hit.sum()/cm.sum(), f1, recall.mean(), *recall, cm[0, 1]/support[0], cm[1, 0]/support[1]]
    return {key: 100 * value for key, value in zip(MAIN_METRICS, values)}


def choose_model(x, y, tools, method):
    owners = np.unique(tools)
    assert len(owners) == 2
    best_score = -1.
    for params in GRIDS[method]:
        directional = []
        for owner in owners:
            train = tools == owner
            model = estimator(method, params, x.shape[1]).fit(x[train], y[train])
            directional.append(metrics(counts(y[~train], model.predict(x[~train])))["macro_f1"])
        quality = np.mean(directional)
        if quality > best_score + 1e-12:
            best_score, best, best_directions = quality, params, directional
    return best, dict(donor_tools=owners.tolist(), macro_f1=best_directions, parameters=best)


def fit_fold(job):
    test_tool, shots, seed = job["key"]
    name = f"T{test_tool}_k{shots}_s{seed}.npz"
    dest = HERE / "folds" / name
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            if z["signature"].item() == job["signature"]:
                np.testing.assert_array_equal(z["tr"], job["tr"])
                np.testing.assert_array_equal(z["ev"], job["ev"])
                assert z["pred"].shape == (len(ARMS), len(job["ev"]))
                return dest
    fit = dict(m=job["means"], v=job["test_means"], y=job["y"], tool=job["tool"], run=job["run"])
    with threadpool_limits(limits=1):
        spec = source_selection(fit)
        scores = sparse.fit_main(fit["m"], fit["v"], fit["y"], fit["tool"], fit["run"], spec)
        pred = [np.full(len(job["ev"]), 1, dtype=np.int8), scores.argmax(axis=1)]
        selections = {}
        for view, method in product(VIEWS, GRIDS):
            x = job[view].astype(np.float64, copy=False)
            params, choice = choose_model(x, fit["y"], fit["tool"], method)
            classifier = estimator(method, params, x.shape[1]).fit(x, fit["y"])
            pred.append(classifier.predict(job["test_" + view].astype(np.float64, copy=False)))
            selections[f"{view}_{method}"] = choice
    with np.load(job["archived"], allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["tr"], job["tr"])
        np.testing.assert_array_equal(archived["ev"], job["ev"])
        assert spec == json.loads(archived["selection"].item())["row"]["main"]
        np.testing.assert_allclose(scores, archived["main_scores"], rtol=1e-10, atol=1e-10)
        for original in archived["pred"][:, 0, :]:
            np.testing.assert_array_equal(pred[1], original)
    with NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as temp:
        np.savez_compressed(temp, tr=job["tr"], ev=job["ev"], arms=np.array(ARMS), pred=np.array(pred, np.int8),
                            choices=json.dumps(selections), historic_spec=json.dumps(spec), signature=job["signature"])
    Path(temp.name).replace(dest)
    return dest


def protocol():
    return dict(tools=TOOLS, shots_per_source_tool_per_stage=SHOTS, real_draws=DRAWS, methods=ARMS,
                features=dict(means=["Fx_mean", "Fy_mean", "Fz_mean"], stats28=NAMES),
                input="One archived central 4096-point stable dynamometer slice per file; source counts are 6*k.",
                labels="Fixed prior per-tool VB turnpoints; held labels are used to score only.",
                fitting="Two sampled source tools validate each other. Mean unweighted three-class macro-F1 "
                        "selects hyperparameters. Ties use the listed grid order. Refit using the same two "
                        "sampled source tools together. StandardScaler refitted at each fit except RF.",
                rbf_gamma="gamma_multiplier / feature_dimension after standardization", grids=GRIDS,
                random_forest=dict(n_estimators=160, max_features="sqrt", random_state=42),
                references="Always-middle is a constant reference. The historic calibrated mean-force SVM "
                           "re-executes its original source-only selector and compares every score with its archive.",
                aggregation="Equal weight per held tool, budget and real draw. Confusion counts sum repeated predictions.",
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__),
                sha256={p.name: digest(p) for p in
                        (Path(__file__), HERE/"force_statistics.py", DATA/"prepared.json", DATA/"turnpoints.json",
                         OLD/"sample_manifest.csv", OLD/"protocol.json", Path(sparse.__file__),
                         Path(sparse.ordinal.__file__), Path(sys.modules[source_selection.__module__].__file__))})


def make_jobs(table, means, stats, signature):
    draw_path = OLD / "sample_manifest.csv"
    draws = pd.read_csv(draw_path)
    cols = ["signal_row", "file", "tool", "run", "stage_code"]
    pd.testing.assert_frame_equal(table.iloc[draws.signal_row][cols].reset_index(drop=True), draws[cols])
    assert not draws.duplicated(["sample_seed", "signal_row"]).any()
    previous = json.loads((OLD / "protocol.json").read_text(encoding="utf-8"))
    archive_signature = previous.pop("signature")
    assert archive_signature == hashlib.sha256(json.dumps(previous, sort_keys=True, allow_nan=False).encode()).hexdigest()
    archive_dir = OLD / "fits" / archive_signature
    for held, shots, seed in product(TOOLS, SHOTS, DRAWS):
        selected = draws[(draws.sample_seed == seed) & (draws.draw_order <= shots) & (draws.tool != held)]
        sizes = selected.groupby(["tool", "stage_code"]).size()
        assert len(sizes) == 6 and sizes.eq(shots).all()
        tr = np.sort(selected.signal_row.to_numpy())
        ev = np.flatnonzero(table.tool.to_numpy() == held)
        assert len(ev) == 928 and not np.intersect1d(tr, ev).size
        name = f"T{held}_k{shots}_s{seed}.npz"
        assert (archive_dir / name).is_file()
        yield dict(key=(held, shots, seed), signature=signature, tr=tr, ev=ev, archived=archive_dir / name,
                   means=means[tr], test_means=means[ev], stats28=stats[tr], test_stats28=stats[ev],
                   y=table.stage_code.to_numpy()[tr], tool=table.tool.to_numpy()[tr], run=table.run.to_numpy()[tr])


def summarize(table, jobs):
    records, predictions, selections = [], [], []
    for job in jobs:
        held, shots, seed = job["key"]
        tags = dict(held=held, shots=shots, budget=6*shots, draw=seed)
        with np.load(HERE / "folds" / f"T{held}_k{shots}_s{seed}.npz", allow_pickle=False) as z:
            assert z["signature"].item() == job["signature"] and z["arms"].tolist() == ARMS
            files = table.iloc[z["ev"]][["signal_row", "file", "run", "stage_code"]].reset_index(drop=True)
            truth = files.stage_code.to_numpy()
            votes = z["pred"]
            for arm, vote in zip(ARMS, votes):
                cm = counts(truth, vote)
                records.append(dict(**tags, arm=arm, **metrics(cm), **dict(zip(CELL_NAMES, cm.flatten()))))
            predictions.append(pd.concat([files.assign(**tags), pd.DataFrame(votes.T, columns=ARMS)], axis=1))
            for arm, info in json.loads(z["choices"].item()).items():
                selections.append(dict(**tags, arm=arm, **info))
    results = pd.DataFrame(records)
    assert len(results) == len(ARMS)*27 and results[list(CELL_NAMES)].sum(axis=1).eq(928).all()
    results.to_csv(HERE/"逐划分指标.csv", index=False, encoding="utf-8-sig")
    for group, filename in [(["arm"], "总体指标"), (["arm","held"], "逐刀指标"), (["arm","budget"], "分预算指标")]:
        agg = results.groupby(group, sort=False).agg({**{m:"mean" for m in MAIN_METRICS},
                                                     **{n:"sum" for n in CELL_NAMES}})
        agg.to_csv(HERE/(filename+".csv"), encoding="utf-8-sig")
    held_preds = pd.concat(predictions, ignore_index=True)
    assert not held_preds.duplicated(["signal_row", "shots", "draw"]).any() and len(held_preds) == 2784*9
    held_preds.to_csv(HERE/"逐文件预测.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    (HERE/"源刀选参.json").write_text(json.dumps(selections, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results.groupby("arm", sort=False)[["accuracy","macro_f1","early_recall"]].mean().round(4).to_string(),flush=True)


def run(workers):
    table, means = read_source()
    stats = load_statistics(table, means)
    config = json.dumps(protocol(), ensure_ascii=False, indent=2)
    signature = hashlib.sha256(config.encode("utf-8")).hexdigest()
    jobs = list(make_jobs(table, means, stats, signature))
    (HERE/"protocol.json").write_text(config, encoding="utf-8")
    (HERE/"folds").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fit_fold, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            path = future.result()
            print(f"{index:02d}/{len(futures)} {path.stem}", flush=True)
    summarize(table, jobs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=3)
    run(cli.parse_args().workers)
