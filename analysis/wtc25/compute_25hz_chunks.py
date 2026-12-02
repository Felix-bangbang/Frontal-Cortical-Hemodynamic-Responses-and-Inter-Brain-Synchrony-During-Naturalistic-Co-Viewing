#!/usr/bin/env python3
"""Memory-bounded native-25-Hz WTC using official PyWavelets CWT and the original smoothing definition in independent 8-row worker processes.

Each chunk calculates all columns of an A-B pairing matrix with 25-Hz time samples and scales.
The final merge asserts complete SCI-valid channel pair coverage; incomplete/partial files are never final.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import time,sys,argparse,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from wtc25_core import WORK,CACHE,OUT,TRIMS,get_participants,cwt_auto,fast_batch
CHUNKDIR=WORK/'native25_chunks';CHUNKDIR.mkdir(exist_ok=True)

def task(film,typ,analysis,ch,r0,r1):
 outfile=CHUNKDIR/f'{film}_{typ}_{analysis}_ch{ch:02d}_rows{r0:02d}-{r1:02d}.npz'
 if outfile.exists():
  try:
   with np.load(outfile,allow_pickle=False) as z:
    arr=z['wtc']
    if arr.shape==(4,r1-r0,(46 if analysis=='raw92' else 44)):
     return str(outfile),0
  except Exception:pass
  outfile.unlink(missing_ok=True)
 start=time.monotonic();P,good,AI,BI=get_participants(analysis)
 X=np.load(CACHE/f'{film}_{typ}_{"92" if analysis=="raw92" else "clean_88"}.npy',mmap_mode='r')[:,ch]
 wb={};sb={}
 for b in BI:
  if good[b,ch]:wb[b],sb[b]=cwt_auto(X[b])
 out=np.full((len(TRIMS),r1-r0,len(BI)),np.nan,np.float32)
 selection=np.flatnonzero(good[BI,ch])
 for ia in range(r0,r1):
  a=AI[ia]
  if not good[a,ch]:continue
  wa,sa=cwt_auto(X[a]);tmp=out[:,ia-r0]
  for off in range(0,len(selection),3):
   cols=selection[off:off+3]
   result=fast_batch(wa,sa,np.stack([wb[BI[j]] for j in cols]),np.stack([sb[BI[j]] for j in cols]))
   tmp[:,cols]=result.T
  del wa,sa
 temp=outfile.with_suffix('.writing')
 with temp.open('wb') as fh:np.savez_compressed(fh,wtc=out,row_start=r0,row_stop=r1)
 os.replace(temp,outfile)
 return str(outfile),round(time.monotonic()-start,1)

def merge(film,typ,analysis,ch,step):
 P,good,AI,BI=get_participants(analysis)
 dest=OUT/f'{film}_{typ}_{analysis}_ch{ch:02d}.npz'
 if dest.exists():return str(dest)
 out=np.full((len(TRIMS),len(AI),len(BI)),np.nan,np.float32)
 for r0 in range(0,len(AI),step):
  r1=min(r0+step,len(AI));path=CHUNKDIR/f'{film}_{typ}_{analysis}_ch{ch:02d}_rows{r0:02d}-{r1:02d}.npz'
  if not path.exists():raise FileNotFoundError(path)
  with np.load(path) as z:
   assert (z['row_start']==r0)&(z['row_stop']==r1)
   out[:,r0:r1]=z['wtc']
 expected=(good[AI,ch,None]&good[None,BI,ch])
 assert np.array_equal(np.isfinite(out[0]),expected),(film,typ,analysis,ch,int(expected.sum()),np.isfinite(out[0]).sum())
 tmp=dest.with_suffix('.writing')
 with tmp.open('wb') as fh:np.savez_compressed(fh,wtc=out)
 os.replace(tmp,dest)
 return str(dest)

if __name__=='__main__':
 from check_environment import ROOT
 p=argparse.ArgumentParser();p.add_argument('--films',default='Comedy');p.add_argument('--types',default='hbr');p.add_argument('--analyses',default='raw92');p.add_argument('--channels',default='0');p.add_argument('--workers',type=int,default=2);p.add_argument('--step',type=int,default=8)
 args=p.parse_args();t=time.monotonic();jobs=[];config=[]
 for film in args.films.split(','):
  for typ in args.types.split(','):
   for analysis in args.analyses.split(','):
    P,_,AI,_=get_participants(analysis)
    for ch in (range(24) if args.channels.lower()=='all' else [int(c) for c in args.channels.split(',')]):
     config.append((film,typ,analysis,ch))
     for r0 in range(0,len(AI),args.step):
      r1=min(r0+args.step,len(AI))
      path=CHUNKDIR/f'{film}_{typ}_{analysis}_ch{ch:02d}_rows{r0:02d}-{r1:02d}.npz'
      if not path.exists():jobs.append((film,typ,analysis,ch,r0,r1))
 print('CHUNK JOBS',len(jobs),'TARGETS',len(config),'WORKERS',args.workers,flush=True)
 with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as exe:
  fut={exe.submit(task,*j):j for j in jobs}
  for idx,f in enumerate(as_completed(fut),1):
   try:print('DONE',idx,'/',len(fut),f.result(),'elapsed',round(time.monotonic()-t,1),flush=True)
   except Exception:print('ERROR',fut[f]);traceback.print_exception(f.exception());raise
 for c in config:print('MERGED',merge(*c,args.step),flush=True)
 print('CHUNKS COMPLETE',round(time.monotonic()-t,1),flush=True)
