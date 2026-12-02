#!/usr/bin/env python3
"""Build and time each independently specified full-token cost witness."""
import os
from pathlib import Path
import subprocess
import tempfile
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from bounds import FORMATS,Shape
print('# GCC '+subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()+
      ' -O3 -march=znver2 -ffast-math -std=c++17; CPU 48; median of 15 dependent batches',flush=True)
print('# format D weights+KV(B) TSC/add min_TSC/token median_TSC/token min_core_est median_core_est final_token',flush=True)
with tempfile.TemporaryDirectory(dir=ROOT) as folder:
    tmp=Path(folder)
    for i,fmt in enumerate(FORMATS):
        ds=[d for d in range(8,192,8) if Shape(64,d,4,1,2*d,64,fmt).space()['budget']<=32768]
        cases=[max(ds)] + ([32] if fmt=='int8' and max(ds)!=32 else [])
        for d in cases:
            subprocess.run(['g++','-O3','-march=znver2','-ffast-math','-std=c++17',
                            f'-DFORMAT={i}',f'-DWIDTH={d}',str(ROOT/'decoder.cpp'),'-o','decoder'],
                           cwd=tmp,env=dict(os.environ,TMPDIR=folder),check=True)
            row=subprocess.check_output(['taskset','-c','48','./decoder'],cwd=tmp,text=True)
            print(fmt,*row.split()[1:],flush=True)
