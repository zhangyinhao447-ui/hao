"""Run the six held-cutter folds serially on the single GPU, with separate source fits."""
import argparse
from pathlib import Path
import subprocess
import sys
from original_hi import ROOT

def call(args):
    print('Running',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['Hi-MDTCN','CDAGAN','both'],default='both',nargs='?')
    p.add_argument('--require-original',action='store_true')
    a=p.parse_args()
    methods=['Hi-MDTCN','CDAGAN'] if a.method=='both' else [a.method]
    for method in methods:
        prerequisites=([ROOT/'original/Hi-MDTCN'/f'c{h}'/'published_checkpoint.json' for h in (1,4,6)]
            if method=='Hi-MDTCN' else [ROOT/'original/CDAGAN/replay.json'])
        if a.require_original:
            assert all(p.is_file() for p in prerequisites),prerequisites
        for dataset,tools in [('PHM',(1,4,6)),('M2',(4,5,6))]:
            for h in tools:
                call(['unified.py',method,dataset,'--fold',h])
                if (ROOT/'geometry'/dataset/str(h)/'source_geometry.json').is_file():
                    call(['cached_calibration.py',method,h,'--dataset',dataset])
                else:
                    call(['calibrate.py','prepare',dataset,h])
                    call(['calibrate.py',method,dataset,h])

if __name__=='__main__':
    main()
