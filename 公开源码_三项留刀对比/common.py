"""Experiment file layout, immutable input data and audit receipts."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
CACHE = WORK / '跨刀磨损_近三年五法对比' / 'input'
OLD = WORK / '晚期噪声直生_整刀配对实验'
PUBLIC = WORK / '作者源码_整刀校准对比'
SETS = {'M2': (4, 5, 6), 'PHM': (1, 4, 6)}
SEEDS = (42, 2026, 3407)
DEPS = WORK / 'tmp/公开基线候选_20261205/deps'
sys.path.insert(0, str(DEPS))

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as src:
        for block in iter(lambda: src.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, path)

def save(path, arrays, **details):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    dump(path.with_suffix('.json'), dict(sha256=digest(path), **details))

def valid(path):
    return path.exists() and path.with_suffix('.json').exists() and read(path.with_suffix('.json'))['sha256']==digest(path)

def upstream(method, name):
    entry = next(r for r in read(ROOT/'source_files.json') if r['method']==method and r['file']==name)
    path = ROOT/'upstream'/method/name
    assert digest(path) == entry['sha256'], path
    return path

def waves(dataset):
    meta = read(CACHE/f'{dataset}_manifest.json')
    assert digest(meta['force_path']) == meta['waves_sha'] and meta['rate']==25000
    a = np.load(meta['force_path'], mmap_mode='r')
    assert a.shape[1:]==(3,4096)
    return a
