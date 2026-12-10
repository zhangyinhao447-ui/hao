"""Fetch individual files from author commits and verify their Git blob identifiers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parent
PROJECTS={
    'Flore':('PatRuediger/domain_gap_milling_tool_wear','b1757f6407b89479f07c902d461317503c62a062',
             ['README.md','LICENSE','requirements.txt','modelPipelines.py','modelPipelinesTL.py','configs/base_training.yaml',
              'configs/zero_shot_inference.yaml','config_oop.yaml','run_new.py']),
    'DFD':('DFDImpl/DFD','beab4bc774baf2c1609f9a05875f27f0dfe53c28',
           ['README.md','DFD/README.md','DFD/model/model.py','DFD/model/modules.py','DFD/model/lr_scheduler.py',
            'DFD/main.py','DFD/configs/load0-load500.py','DFD/dataset/dirg_dataset.py','DFD/data/dirg.py']),
    'CASS':('ywzhu2022/CASS','cb6cabab8f103c78a50ed8fc8e34db122e4ed0a4',
            ['README.md','LICENSE','CASS','CASS.py','SFROR.py','Data_ Preprocessing.py']),
}


def download(task):
    key,repo,commit,rel,blob=task
    out=ROOT/'upstream'/key/rel
    url='https://raw.githubusercontent.com/'+repo+'/'+commit+'/'+urllib.parse.quote(rel)
    data=out.read_bytes() if out.exists() else urllib.request.urlopen(url,timeout=35).read()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==blob,(key,rel)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(data)
    return dict(method=key,repository=repo,commit=commit,file=rel,blob=blob,sha256=hashlib.sha256(data).hexdigest())


if __name__=='__main__':
    manifest=ROOT/'source_files.json'
    rows=json.loads(manifest.read_text('utf8')) if manifest.exists() else []
    stored={(r['method'],r['commit'],r['file']):r['blob'] for r in rows}
    tasks=[]
    for key,(repo,commit,paths) in PROJECTS.items():
        if all((key,commit,p) in stored for p in paths):
            files={p:stored[key,commit,p] for p in paths}
        else:
            tree=subprocess.check_output(['git','ls-tree','-r',commit],cwd=ROOT.parent/'tmp'/'公开基线候选_20261205'/key).decode()
            files={s.split('\t',1)[1]:s.split()[2] for s in tree.splitlines()}
        tasks.extend((key,repo,commit,p,files[p]) for p in paths)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(download,tasks))
    manifest.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    print('Verified Git blobs',len(rows))
