"""Reproduce the full M2 round or verify the archived predictions, inputs and wave comparisons."""
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from experiment import HERE, OUT, CAL, SEEDS, audit, rec, local, digest, metadata


def verify():
    meta,_=metadata()
    inputs={}
    outputs={}
    fits=0
    comparisons=0
    for held in (4,5,6):
        base,_,plan=audit.fold(held)
        source_path=OUT/f"source_spectrum_T{held}.npz"
        source=audit.data(source_path)
        selected=meta.iloc[source["rows"]]
        assert (selected.tool==held).all() and (selected.stage_code==2).all()
        assert len(selected)==((meta.tool==held)&(meta.stage_code==2)).sum()
        assert json.loads(source_path.with_suffix(".json").read_text(encoding="utf8"))["rules"]==digest(HERE/"spectral.py")
        for seed in SEEDS:
            path=OUT/f"comparison_T{held}_s{seed}.npz"
            z=audit.data(path)
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            old_path=CAL/"results"/f"fit_T{held}_s{seed}.npz"
            old=audit.data(old_path)
            assert info["fit_rules"]==digest(HERE/"train.py") and info["lock"]==digest(CAL/"results"/"locked.json")
            assert info["original_fit"]==digest(old_path) and info["mapping"]==digest(local.old_paths(held)["E"])
            assert info["endpoints"]==digest(local.old_paths(held)["F"])
            assert info["counts"]==[0,0,len(plan["donor"])] and set(info["donors"])=={4,5,6}-{held}
            for name,sha in info["spectral_inputs"].items():
                assert sha==digest(OUT/name)
            for k in ("left","right","donor"):
                np.testing.assert_array_equal(plan[k],z[k])
            for k in ("tr","te"):
                np.testing.assert_array_equal(base[k],z[k])
            for arm in ("mu_only","parallel","revised"):
                np.testing.assert_array_equal(z["features_"+arm][:,:3],old["features_mono"][:,:3])
            for arm in ("single","mono"):
                np.testing.assert_array_equal(z["pred_"+arm],old["pred_"+arm])
            fits+=sum(map(len,info["logs"].values()))
            comparisons+=len(z["te"])
            outputs[path.name]=info["sha256"]
            inputs[old_path.name]=info["original_fit"]
    assert fits==36 and comparisons==8352
    wavefile=OUT/"T5原图同位置新旧波形.npz"
    audit.data(wavefile)
    info=json.loads(wavefile.with_suffix(".json").read_text(encoding="utf8"))
    assert info["inverse"]==digest(rec.HERE/"reconstruct.py") and info["decoder"]==digest(HERE/"waves.py")
    assert info["donor"]==4 and info["plan"]==92 and info["gan_seed"]==42
    wave=pd.read_csv(HERE/"波形_逐文件逐方向.csv")
    assert len(wave)==405 and wave.file.nunique()==15 and (wave.donor!=wave.tool).all()
    all_pred=pd.read_csv(HERE/"全部逐文件预测.csv.gz")
    assert len(all_pred)==comparisons and meta.file.nunique()==all_pred.file.nunique()==2784
    assert not all_pred.duplicated(["seed","file"]).any()
    manifest=dict(held=[4,5,6],seeds=list(SEEDS),late_positions_per_fold=[186,205,195],
                  original_files=2784,target_file_seed_predictions=comparisons,local_generator_fits=fits,
                  new_waveform_evaluation_seed=42,waveform_files=15,waveform_axes=45,first_stage_exact=True,
                  original_predictions_reproduced=True,inputs=inputs,outputs=outputs,
                  code={p.name:digest(p) for p in sorted(HERE.glob("*.py"))})
    (HERE/"实验核验.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    print("Verified 9 matched fold/seed cells, 36 new local GAN fits, 2784 files, 45 waveform comparisons.",flush=True)


def run(script,*args):
    subprocess.run([sys.executable,"-u",str(HERE/script),*map(str,args)],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    if not parser.parse_args().verify_only:
        for t in (4,5,6):
            run("spectral.py",t)
        for t in (4,5,6):
            run("train.py",t)
        run("compare.py","classification")
        for t in (4,5,6):
            run("waves.py",t)
        run("compare.py","waves")
        run("plot_wave.py")
    verify()
