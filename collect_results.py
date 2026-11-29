import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

p=argparse.ArgumentParser()
p.add_argument('results')
p.add_argument('--output',default='results.zip')
p.add_argument('--predictions',action='store_true')
p.add_argument('--weights',action='store_true')
a=p.parse_args()
root=Path(a.results).resolve()
if not (root/'manifest.json').exists():raise SystemExit('Missing run manifest.')
out=Path(a.output).resolve()
with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(root.rglob('*')):
        if not f.is_file() or f==out:continue
        if f.suffix.lower() in ('.csv','.json','.txt','.pdf','.png','.svg') or (a.predictions and f.name=='predictions.npz') or (a.weights and f.name.endswith('.weights.h5')):
            z.write(f,f.relative_to(root))
print(out)
