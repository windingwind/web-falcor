"""Run with python run.py OUTDIR. Requires clang++, numpy and scipy. All scenes are synthetic."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
src = here.parents[2]/'packages/render-passes/src/RasterLighting'
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=True)
shader = (src/'SampledSkyGGX.slangh').read_text()
kernel = shader[shader.index('float2 skySampleShift'):shader.index('// Project the material tangent')]
kernel = kernel.replace('out float3 weight','float3& weight')
directional = (src/'DirectionalSky.slangh').read_text()
hash_body = directional[directional.index('uint skyHash'):directional.index('/** Alpha mask')]
with tempfile.TemporaryDirectory() as tmp:
    build = Path(tmp)
    (build/'production.inc').write_text(hash_body + kernel)
    exe = build/'furnace'
    subprocess.run(['clang++','-std=c++17','-O2','-I',build,here/'furnace.cpp','-o',exe],check=True)
    rows = []
    for line in subprocess.check_output([exe],text=True).splitlines():
        count,p,angle,k,c,measured = map(float,line.split())
        target = (1.,.5,0.)[int(c)]
        err = measured-target
        rows.append(dict(samples=int(count),roughness=p,view=angle,rotation=k*11.25,coverage=int(c),visibility=measured,error=err))
        if c != 1: assert abs(err)<=1e-6
        elif count==64: assert abs(err)<=.04
    (out/'fixed.json').write_text(json.dumps(rows,indent=2)+'\n')
    for count in [4,16,64,256]:
        print('N',count,'max half error',max(abs(r['error']) for r in rows if r['samples']==count and r['coverage']==1))
    with (out/'batches.txt').open('w') as stream:
        subprocess.run([exe,'batches'],stdout=stream,check=True)
subprocess.run([sys.executable,'-W','error',here/'check_batches.py',out],check=True)
