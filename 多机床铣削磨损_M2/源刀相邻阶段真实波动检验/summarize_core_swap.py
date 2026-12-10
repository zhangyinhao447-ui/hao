"""Summarize the paired experiment without counting repeated draws as new file pairs."""
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def endpoints(p, model):
    sheets = []
    for offset, side in enumerate(("lo", "hi")):
        prefix = model + "_" + side + "_"
        meta = p[["held", "shots", "seed", "fitting", "validating", "selector", "boundary", "band"]].copy()
        meta["stage"] = p.boundary + offset
        meta["file"] = p["file_" + side]
        meta["partner"] = p["file_" + ("hi" if side == "lo" else "lo")]
        pred = p.filter(regex="^" + prefix).rename(columns=lambda c: c[len(prefix):])
        sheets.append(pd.concat([meta, pred], axis=1))
    return pd.concat(sheets, ignore_index=True)


def summarize(p, model="adapt"):
    deltas = ["fixed_delta", model + "_delta"]
    edge = p.groupby(["row_lo", "row_hi"])[deltas].mean()
    e = endpoints(p, model)
    mean_correct, fused_correct = e.main.eq(e.stage), e.original.eq(e.stage)
    aux_correct = e.aux_original.eq(e.stage)
    out = dict(pair_observations=len(p), distinct_pairs=len(edge), distinct_files=e.file.nunique(),
               directional_cells=p[["held", "fitting", "shots", "seed"]].drop_duplicates().shape[0],
               endpoints=len(e), mean_correct=int(mean_correct.sum()), original_correct=int(fused_correct.sum()),
               swapped_correct=int(e.swapped.eq(e.stage).sum()), fixes=int((~mean_correct & fused_correct).sum()),
               harms=int((mean_correct & ~fused_correct).sum()), aux_correct=int(aux_correct.sum()),
               aux_swapped_correct=int(e.aux_swapped.eq(e.stage).sum()),
               aux_fixes=int((~mean_correct & aux_correct).sum()), aux_harms=int((mean_correct & ~aux_correct).sum()),
               admissions=int(e.allowed_original.sum()), admitted_swapped=int(e.allowed_swapped.sum()))
    for col in deltas:
        x = edge[col]
        out[col] = x.mean()
        out[col + "_positive"] = int((x > 0).sum())
        out[col + "_ties"] = int((x == 0).sum())
        out[col + "_ordering"] = ((x > 0).sum() + .5 * (x == 0).sum()) / len(x) if len(x) else np.nan
    return out


def run():
    pairs = pd.read_csv(HERE / "逐文件配对.csv")
    audit = pd.read_csv(HERE / "匹配覆盖.csv")
    keys = ["held", "shots", "seed", "fitting", "validating", "selector", "boundary", "band"]
    counts = pairs.groupby(keys).size().reindex(pd.MultiIndex.from_frame(audit[keys]), fill_value=0)
    np.testing.assert_array_equal(counts.to_numpy(), audit.pairs)
    for side in ("row_lo", "row_hi"):
        assert not pairs.duplicated(keys + [side]).any()
    physical = pairs[pairs.band == "matched"]
    order = ["held", "shots", "seed", "fitting", "boundary", "row_lo", "row_hi"]
    a, b = [p.sort_values(order).reset_index(drop=True) for _, p in physical.groupby("selector", sort=True)]
    pd.testing.assert_frame_equal(a[order + ["adapt_delta"]], b[order + ["adapt_delta"]])

    pooled = []
    for (selector, boundary, band), p in pairs.groupby(["selector", "boundary", "band"]):
        for model in ("direct", "adapt"):
            pooled.append(dict(selector=selector, boundary=boundary, band=band, model=model, **summarize(p, model)))
    pd.DataFrame(pooled).to_csv(HERE / "配对汇总.csv", index=False, encoding="utf-8-sig")

    directional = []
    hard = pairs[pairs.band == "both_weak"]
    for selector in ("fixed", "archived"):
        for s in (0, 1):
            for fit, valid in permutations((4, 5, 6), 2):
                g = hard[(hard.selector == selector) & (hard.boundary == s) & (hard.fitting == fit) & (hard.validating == valid)]
                row = summarize(g)
                passes = row["distinct_pairs"] >= 3 and all(row[model + "_delta"] > 0 and
                         row[model + "_delta_ordering"] > .5 for model in ("fixed", "adapt"))
                directional.append(dict(selector=selector, boundary=s, fitting=fit, validating=valid,
                                        directional_pass=passes, **row))
    dirs = pd.DataFrame(directional)
    dirs.to_csv(HERE / "严格配对逐方向.csv", index=False, encoding="utf-8-sig")
    for (selector, s), g in dirs.groupby(["selector", "boundary"]):
        ok = g.set_index(["fitting", "validating"]).directional_pass
        reciprocal = [(a,b) for a,b in combinations((4,5,6), 2) if ok.loc[a,b] and ok.loc[b,a]]
        print(selector, s, "reciprocal qualifying tool pairs", reciprocal)
    cases = endpoints(hard, "adapt")
    supported = cases[(cases.main != cases.stage) & (cases.aux_original == cases.stage)]
    supported.to_csv(HERE / "严格配对主支错辅助对的文件.csv", index=False, encoding="utf-8-sig")
    print(supported.groupby(["selector", "boundary", "gate"]).size().to_string())


if __name__ == "__main__":
    run()
