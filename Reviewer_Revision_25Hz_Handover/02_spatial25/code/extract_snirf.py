#!/usr/bin/env python3
"""Extract 92 SNIRF recordings from eight user-provided ZIPs locally. Nothing is uploaded."""
import argparse, zipfile, shutil, re
from pathlib import Path
PAT = re.compile(r'(friend|stranger)_(\d{2})_(215|330)_([1-6])\.snirf$')

def extract(zip_dir, output, limit=0):
    output.mkdir(parents=True,exist_ok=True)
    archives = [zip_dir/f'{g}{i}.zip' for g in ('friend','stranger') for i in range(1,5)]
    missing=[str(p) for p in archives if not p.is_file()]
    if missing:raise FileNotFoundError('Missing ZIP files: '+str(missing))
    indexed=[]
    for zp in archives:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                m=PAT.search(name)
                if m is None or '__MACOSX' in name or Path(name).name.startswith('._'):continue
                indexed.append((zp,name,m.group(0),z.getinfo(name).file_size))
    if len(indexed)!=92 or len({v[2] for v in indexed})!=92:
        raise RuntimeError(f'Expected 92 distinct recordings, found {len(indexed)}.')
    for j,(zp,inside,basename,size) in enumerate(sorted(indexed,key=lambda row:row[2])[:limit or None],1):
        dest=output/basename
        if dest.exists() and dest.stat().st_size==size:continue
        with zipfile.ZipFile(zp) as z, z.open(inside) as src, dest.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        assert dest.stat().st_size==size
    print(f'Archive index: 92 unique recordings; locally extracted {len(list(output.glob("*.snirf")))} recordings')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--zip-dir',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    extract(args.zip_dir.resolve(),Path(__file__).resolve().parents[1]/'raw',args.limit)
