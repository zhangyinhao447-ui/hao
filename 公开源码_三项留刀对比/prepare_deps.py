"""Install the reference Keras backend and transport loss from PyPI in an isolated path."""
import hashlib
import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from common import DEPS, ROOT

cache=DEPS.parent/'wheels'
cache.mkdir(parents=True,exist_ok=True)
tags=set(sys_tags())
def get(line):
    name,version=line.split('==')
    with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=25) as io:
        records=json.load(io)['urls']
    wheels=[r for r in records if r['packagetype']=='bdist_wheel' and
            bool(parse_wheel_filename(r['filename'])[3] & tags)]
    rec=(wheels or [r for r in records if r['packagetype']=='sdist'])[0]
    out=cache/rec['filename']
    if not out.exists():
        with urllib.request.urlopen(rec['url'],timeout=45) as io:
            out.write_bytes(io.read())
    assert hashlib.sha256(out.read_bytes()).hexdigest()==rec['digests']['sha256']
    return str(out)
if __name__=='__main__':
    lines=(ROOT/'requirements-pinned.txt').read_text().splitlines()
    with ThreadPoolExecutor(8) as executor:
        files=list(executor.map(get,lines))
    subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--disable-pip-version-check','--target',str(DEPS),
                    '--no-index','--no-deps','--no-build-isolation',*files],check=True)
