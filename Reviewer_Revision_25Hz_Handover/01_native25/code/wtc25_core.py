#!/usr/bin/env python3
"""Full 25-Hz Morlet WTC (genuine PyWavelets) on the native-rate film segments, all 64 scales and all 25-Hz samples.
Segment lengths are film-specific (the repository's common lengths, metadata/film_lengths.json); the
smoothing, cone of influence and window positions are set up for each length by context(n).

Computes complete A x B matrix, all 24 homologous channels, and trims via 50s window restriction.
Stores one channel matrix per condition/chromophore/analysis. This implementation is numerically
validated against the unbatched 25-Hz reference coherence.wavelet_coherence(), NOT a 5-Hz approximation.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,time,traceback,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy import fft
from scipy.ndimage import convolve1d
BASE=Path(__file__).resolve().parents[1];SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
import coherence, pywt
CACHE=BASE/'cache';OUT=BASE/'channel';OUT.mkdir(parents=True,exist_ok=True)
FS=25.;TRIMS=np.array([0,30,60,120],int)
SC=coherence.scales(FS)
INV=(1/SC)[:,None].astype(np.float32)
SIGMA=SC/(coherence.OMEGA0/(2*np.pi))/coherence.FOURIER_FACTOR
steps=.6/(2*np.log2(SC[-1]/SC[0])/(len(SC)-1))
weights=np.r_[steps%1,np.ones(2*round(steps)-1),steps%1].astype(np.float32);weights/=weights.sum()
WIDTH=int(50*FS)
_CTX={}

def context(N):
 """Length-dependent constants: FFT padding, Gaussian kernel, cone of influence, window starts and trims."""
 if N not in _CTX:
  NPAD=fft.next_fast_len(N+int(4*SIGMA.max())+1)
  K=np.exp(-.5*np.outer(SIGMA**2,(2*np.pi*fft.fftfreq(NPAD))**2)).astype(np.float32)
  VALID=~(np.minimum(np.arange(N),N-1-np.arange(N))[None,:]<np.sqrt(2)*SC[:,None])
  COUNTS=np.r_[0,np.cumsum(VALID.sum(axis=0))]
  STARTS=np.arange(0,N-WIDTH+1,int(FS));DEN=COUNTS[STARTS+WIDTH]-COUNTS[STARTS]
  MASKS=[(STARTS>=tr*FS)&((STARTS+WIDTH)<=N-tr*FS) for tr in TRIMS]
  assert all(m.any() for m in MASKS)
  _CTX[N]=dict(N=N,NPAD=NPAD,K=K,VALID=VALID,STARTS=STARTS,DEN=DEN,MASKS=MASKS)
 return _CTX[N]

def fast_batch(Wa,Sa,Wb,Sb):
 b=Wb.shape[0];c_=context(Wa.shape[-1]);N,NPAD,K,VALID,STARTS,DEN,MASKS=(c_[k] for k in ('N','NPAD','K','VALID','STARTS','DEN','MASKS'))
 prod=(Wa[None,:,:]*np.conj(Wb))*INV[None,:,:]
 c=fft.ifft(fft.fft(prod,NPAD,axis=2)*K[None,:,:],axis=2)[:,:,:N]
 sxy=convolve1d(c,weights,axis=1,mode='constant')
 with np.errstate(all='ignore'):
  r2=np.clip(np.abs(sxy)**2/(Sa[None,:,:]*Sb),0,1)
 sums=np.where(VALID[None,:,:],r2,0).sum(axis=1)
 sums=np.concatenate([np.zeros((b,1),np.float64),np.cumsum(sums,axis=1,dtype=np.float64)],axis=1)
 ave=(sums[:,STARTS+WIDTH]-sums[:,STARTS])/DEN[None]
 z=np.arctanh(np.clip(np.sqrt(ave),0,1-1e-9))
 return np.stack([z[:,mask].mean(axis=1) for mask in MASKS],axis=1)

def get_participants(analysis):
 if analysis=='raw92':
  p=pd.read_csv(BASE/'metadata'/'participants_sorted.csv');good=np.load(CACHE/'good_92x24.npy')
 else:
  p=pd.read_csv(BASE/'metadata'/'participants_motion_88.csv');good=np.load(CACHE/'good_88x24.npy')
 a=np.flatnonzero(p.role=='A');b=np.flatnonzero(p.role=='B');assert len(a)==len(b) and np.all(p.dyad.values[a]==p.dyad.values[b]);return p,good,a,b

def cwt_auto(x):
 c_=context(x.shape[-1]);N,NPAD,K=c_['N'],c_['NPAD'],c_['K']
 w=pywt.cwt(x.astype(np.float64),SC,coherence.WAVELET,method='fft')[0].astype(np.complex64)
 spec=INV*(np.abs(w)**2)
 # Same time and scale smoothing as coherence.smooth, float32 numerical representation
 sm=fft.ifft(fft.fft(spec,NPAD,axis=1)*K,axis=1)[:,:N]
 a=convolve1d(sm,weights,axis=0,mode='constant').real.astype(np.float32)
 return w,a

def job(film,typ,analysis,ch):
 dest=OUT/f'{film}_{typ}_{analysis}_ch{ch:02d}.npz'
 if dest.exists():return film,typ,analysis,ch,0
 t=time.monotonic();p,good,AI,BI=get_participants(analysis)
 fn=CACHE/f'{film}_{typ}_{"92" if analysis=="raw92" else "clean_88"}.npy'
 X=np.load(fn,mmap_mode='r')[:,ch,:]
 # Precompute only B waves to hold below the container memory limit.
 bwaves={};bautos={}
 for b in BI:
  if good[b,ch]:
   bwaves[b],bautos[b]=cwt_auto(X[b])
 out=np.full((len(TRIMS),len(AI),len(BI)),np.nan,np.float32)
 for ia,a in enumerate(AI):
  if not good[a,ch]:continue
  wa,sa=cwt_auto(X[a])
  choices=np.flatnonzero(good[BI,ch])
  for off in range(0,len(choices),3):
   sel=choices[off:off+3]
   Wb=np.stack([bwaves[BI[j]] for j in sel]);Sb=np.stack([bautos[BI[j]] for j in sel])
   out[:,ia,sel]=fast_batch(wa,sa,Wb,Sb).T
  del wa,sa
 np.savez_compressed(dest,wtc=out)
 return film,typ,analysis,ch,round(time.monotonic()-t,1)

def validate():
 X=np.load(CACHE/'Comedy_hbo_92.npy',mmap_mode='r');p,good,AI,BI=get_participants('raw92')
 a,b=AI[0],BI[0];ch=int(np.flatnonzero(good[a]&good[b])[0])
 w1,s1=cwt_auto(X[a,ch]);w2,s2=cwt_auto(X[b,ch]);got=fast_batch(w1,s1,w2[None],s2[None])[0]
 r2=coherence.wavelet_coherence(X[a,ch].astype(float),X[b,ch].astype(float),FS)[0]
 win=coherence.window_z(r2,FS);want=np.array([win[m].mean() for m in context(X.shape[-1])['MASKS']]);diff=got-want
 print('VALIDATE_25_HZ',ch,'ours',got,'direct',want,'diff',diff,flush=True)
 assert max(abs(diff))<0.00003,'25Hz batched implementation not accurate enough'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--films',default='Audio,Comedy,Horror');ap.add_argument('--types',default='hbo,hbr');ap.add_argument('--analyses',default='raw92,clean88');ap.add_argument('--channels',default='');ap.add_argument('--workers',type=int,default=1);ap.add_argument('--no-validate',action='store_true')
 args=ap.parse_args()
 if not args.no_validate:validate()
 films=args.films.split(',');types=args.types.split(',');analyses=args.analyses.split(',');chs=[int(v) for v in args.channels.split(',')] if args.channels else range(24)
 jobs=[(f,t,a,k) for f in films for t in types for a in analyses for k in chs]
 pending=[j for j in jobs if not (OUT/f'{j[0]}_{j[1]}_{j[2]}_ch{j[3]:02d}.npz').exists()]
 t=time.monotonic();print('JOBS',len(jobs),'PENDING',len(pending),'NPAD',NPAD,'AVAILABLE RAM',flush=True)
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  futs={pool.submit(job,*j):j for j in pending}
  for i,f in enumerate(as_completed(futs),1):
   try:
    print('DONE',i,'/',len(pending),f.result(),'elapsed',round(time.monotonic()-t,1),flush=True)
   except Exception:print('FAILED',futs[f]);traceback.print_exception(f.exception());raise
 print('COMPUTE 25Hz COMPLETE',len(jobs),flush=True)
if __name__=='__main__':main()
