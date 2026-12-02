#!/usr/bin/env python3
"""Only report complete channel matrices with exact SCI-valid pair coverage."""
from pathlib import Path
import csv, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'channel';O=ROOT/'status';O.mkdir(exist_ok=True)
rows=[]
for film in ('Audio','Comedy','Horror'):
 for marker in ('hbo','hbr'):
  for variant,n in (('raw92',46),('clean88',44)):
   done=0;invalid=[]
   source=ROOT/'metadata'/('participants_sorted.csv' if variant=='raw92' else 'participants_motion_88.csv')
   p=pd.read_csv(source)
   a=p[p.role=='A'].reset_index(drop=True)
   b=p[p.role=='B'].reset_index(drop=True)
   if len(a)!=n or len(b)!=n or not np.array_equal(a.dyad,b.dyad):
    raise RuntimeError(f'Invalid dyad ordering: {variant}')
   basegood=np.load(ROOT/'metadata'/'good_92x24.npy')
   p92=pd.read_csv(ROOT/'metadata'/'participants_sorted.csv')
   goodmap={pid:basegood[i] for i,pid in enumerate(p92.id)}
   for ch in range(24):
    path=D/f'{film}_{marker}_{variant}_ch{ch:02d}.npz'
    if not path.exists():continue
    try:
     expected=np.array([goodmap[pid][ch] for pid in a.id])[:,None]&np.array([goodmap[pid][ch] for pid in b.id])[None,:]
     with np.load(path,allow_pickle=False) as z:
      x=z['wtc']
      ok=x.shape==(4,n,n) and all(np.array_equal(np.isfinite(x[t]),expected) for t in range(4))
     if ok:done+=1
     else:invalid.append(ch)
    except Exception:invalid.append(ch)
   rows.append(dict(film=film,marker=marker,analysis=variant,
      completed_channels=done,required_channels=24,invalid_channels=str(invalid),
      ready_for_inference=(done==24 and not invalid)))
with (O/'WTC25_Completion_Status.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows:print(r)
if not all(r['ready_for_inference'] for r in rows):
 raise SystemExit('INCOMPLETE: official all-channel inference is NOT yet available.')
