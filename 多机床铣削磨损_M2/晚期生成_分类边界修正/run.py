"""Reproduce or verify the source-only correction on the three M2 folds."""
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from boundary import HERE, OUT, PREV, FOLDS, SEEDS, audit, digest, metadata


def verify():
    meta,_=metadata()
    predictions=pd.read_csv(HERE/"全部逐文件预测.csv.gz")
    prior=pd.read_csv(PREV/"全部逐文件预测.csv.gz")
    assert len(predictions)==len(prior)==8352 and predictions.file.nunique()==2784
    assert not predictions.duplicated(["seed","file"]).any()
    keyed=predictions.set_index(["seed","file"]).sort_index()
    old=prior.set_index(["seed","file"]).sort_index()
    assert keyed.index.equals(old.index)
    np.testing.assert_array_equal(keyed.truth,meta.set_index("file").loc[keyed.index.get_level_values("file"),"stage_code"])
    for arm in ("real","wear","single","mono","revised"):
        np.testing.assert_array_equal(keyed[f"{arm}_original"],old[arm])
    saved=pd.read_csv(HERE/"分类_三刀等权.csv").set_index(["arm","rule"])
    for arm,rule in (("protected","original"),("protected","source_selected"),("protected_native","original")):
        col=f"{arm}_{rule}"
        scores=[(100*accuracy_score(g.truth,g[col]),100*f1_score(g.truth,g[col],labels=[0,1,2],average="macro"))
                for _,g in predictions.groupby(["held","seed"])]
        np.testing.assert_allclose(np.mean(scores,axis=0),saved.loc[(arm,rule),["acc","macro"]].to_numpy(float),atol=1e-8)
    hashes={}
    moved=0
    total=0
    orders=pd.read_csv(HERE/"生成磨损顺序.csv")
    protected_orders=orders[orders.method=="protected"].set_index(["held","seed","donor"]).sort_index()
    ref_orders=orders[orders.method=="mono"].set_index(["held","seed","donor"]).sort_index()
    np.testing.assert_array_equal(protected_orders[["pairs","violations"]],ref_orders[["pairs","violations"]])
    assert np.max(protected_orders.max_abs_old_wear_score_change_um)<1e-7
    for held in FOLDS:
        lock=json.loads((OUT/f"source_lock_T{held}.json").read_text(encoding="utf8"))
        assert set(lock["sources"])==set(FOLDS)-{held}
        assert lock["validation_sha256"]==digest(OUT/f"source_validation_T{held}.csv")
        cv=pd.read_csv(OUT/f"source_validation_T{held}.csv")
        assert held not in set(cv.donor)|set(cv.validate) and (cv.donor!=cv.validate).all()
        for seed in SEEDS:
            path=OUT/f"boundary_T{held}_s{seed}.npz"
            z=audit.data(path)
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            p=PREV/"results"/f"comparison_T{held}_s{seed}.npz"
            reference=audit.data(p)
            assert info["source_dependency"]==digest(p)
            assert info["rule"]==digest(HERE/"boundary.py") and info["runner"]==digest(HERE/"fit_outer.py")
            np.testing.assert_array_equal(reference["features_mono"][:,:3],z["features_protected"][:,:3])
            np.testing.assert_array_equal(reference["spec_revised"],z["spec_protected"])
            np.testing.assert_array_equal(z["features_protected"][z["support"]],reference["features_mono"][z["support"]])
            changed=z["step"]>0
            assert np.all(z["ref_raw_at_final"][changed,1:]<=-1.001+1e-9)
            total+=len(changed)
            moved+=int(changed.sum())
            hashes[path.name]=digest(path)
    wave=pd.read_csv(HERE/"波形_复核逐轴.csv")
    assert wave.file.nunique()==15 and len(wave)==45 and (wave.donor!=wave.tool).all()
    assert wave.gan_seed.eq(42).all() and not wave.duplicated(["file","axis"]).any()
    f=pd.read_csv(HERE/"原12次翻转的分数分解.csv")
    np.testing.assert_allclose(f.new_late_minus_mid-f.old_late_minus_mid,f.raw_fit_delta+f.scale_delta,atol=1e-9)
    manifest=dict(source_only_inner_gan_fits=18,fold_seed_cells=len(hashes),real_files=2784,file_seed_rows=len(keyed),
                  synthesis_position_seed_pairs=total,adjusted_cores=moved,original_to_revised_flips=len(f),
                  protected_to_original_flips=int((keyed.protected_original!=keyed.mono_original).sum()),
                  waveform_files=wave.file.nunique(),waveform_axes=len(wave),previous_controls_reproduced=True,
                  output_hashes=hashes,code={path.name:digest(path) for path in sorted(HERE.glob("*.py"))})
    (HERE/"核验记录.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"Verified {len(hashes)} cells, {len(keyed)} file/seed predictions, {moved}/{total} updated cores, 45 waveform channels.",flush=True)


def run(name,*args):
    subprocess.run([sys.executable,"-u",str(HERE/name),*map(str,args)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--verify-only",action="store_true")
    if not p.parse_args().verify_only:
        for t in FOLDS:
            run("validate_sources.py",t)
        for t in FOLDS:
            run("fit_outer.py",t)
        run("evaluate.py")
        for t in FOLDS:
            run("check_waves.py",t)
        run("check_waves.py","summary")
        run("plot_margins.py")
    verify()
