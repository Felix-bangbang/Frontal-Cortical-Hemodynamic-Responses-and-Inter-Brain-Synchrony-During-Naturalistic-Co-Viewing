#!/usr/bin/env python3
"""Q2 spatial, frequency and window sensitivity at 25 Hz with PyWavelets 1.8.0.
No inference from a partial channel set. Per-channel arrays saved atomically for restart.
Uses same CWT, scale/time smoothing, COI, Fisher-z WTC as original pipeline.
Window sensitivity is derived from same WTC, no repeated CWT for each duration.
Sub-band (version sub08): signals refiltered 0.02-0.08 Hz on the continuous recording (prepare_spatial.py)
and a separate WTC whose 64 scales span 0.02-0.08 Hz, so neither the signals nor the wavelet scales or
the scale smoothing reach the Mayer-wave range (~0.1 Hz).
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,time,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy import fft
from scipy.signal import resample_poly
from scipy.ndimage import convolve1d
from wtc_config import META,SPATIAL,WORK
CACHE=WORK/'spatial25_cache';OUT=SPATIAL/'wtc_channels';OUT.mkdir(parents=True,exist_ok=True)
P=pd.read_csv(META/'participants_sorted.csv');GOOD=np.load(META/'good_92x24.npy');A=np.flatnonzero(P.role=='A');B=np.flatnonzero(P.role=='B');assert len(A)==len(B)==46 and np.array_equal(P.dyad.to_numpy()[A],P.dyad.to_numpy()[B])
FILMS=('Audio','Comedy','Horror');MARKERS=('hbo','hbr');VERSIONS=('raw','gsr','pc1','sub08');WINDOWS=(50,100,150,'block')
BANDS={'raw':(.02,.10),'gsr':(.02,.10),'pc1':(.02,.10),'sub08':(.02,.08)}

def init_backend(backend):
    if backend=='official':
        import pywt
        if pywt.__version__!='1.8.0':raise RuntimeError(f'Expected PyWavelets 1.8.0; got {pywt.__version__}')
    else:raise ValueError(backend)
    import coherence as c
    return pywt,c

class Kernel:
    def __init__(self,rate,backend,n,band=(.02,.10)):
        self.rate=rate;self.pywt,self.c=init_backend(backend);self.n=n;self.band=band
        centre=self.c.OMEGA0/(2*np.pi);self.s=np.logspace(np.log10(centre*rate/band[1]),np.log10(centre*rate/band[0]),self.c.C.N_SCALES)
        self.inv=(1/self.s)[:,None].astype(np.float32)
        sigma=self.s/(self.c.OMEGA0/(2*np.pi))/self.c.FOURIER_FACTOR
        self.pad=fft.next_fast_len(self.n+int(4*sigma.max())+1)
        self.k=np.exp(-.5*np.outer(sigma**2,(2*np.pi*fft.fftfreq(self.pad))**2)).astype(np.float32)
        steps=.6/(2*np.log2(self.s[-1]/self.s[0])/(len(self.s)-1));ker=np.r_[steps%1,np.ones(2*round(steps)-1),steps%1];self.ker=(ker/ker.sum()).astype(np.float32)
        edge=np.minimum(np.arange(self.n),self.n-1-np.arange(self.n));valid=edge[None,:]>=np.sqrt(2)*self.s[:,None]
        self.valid={'full':valid}
        self.count={k:np.r_[0,np.cumsum(m.sum(0))] for k,m in self.valid.items()}
        self.names=['full_50s','full_100s','full_150s','full_block']
    def wave(self,x):
        w=self.pywt.cwt(x.astype(float),self.s,self.c.WAVELET,method='fft')[0].astype(np.complex64)
        auto=convolve1d(fft.ifft(fft.fft(self.inv*np.abs(w)**2,self.pad,axis=1)*self.k,axis=1)[:,:self.n],self.ker,axis=0,mode='constant').real.astype(np.float32)
        return w,auto
    def block(self,R):
        out=[]
        for band,windows in [('full',WINDOWS)]:
            s=np.where(self.valid[band][None],R,0).sum(axis=1);cs=np.c_[np.zeros(len(s)),np.cumsum(s,axis=1,dtype=np.float64)];cnt=self.count[band]
            for w in windows:
                width=self.n if w=='block' else int(w*self.rate);starts=np.arange(0,self.n-width+1,int(self.rate));den=cnt[starts+width]-cnt[starts]
                assert den.min()>0
                mean=(cs[:,starts+width]-cs[:,starts])/den[None]
                out.append(np.arctanh(np.clip(np.sqrt(np.maximum(mean,0)),0,1-1e-9)).mean(1))
        return np.stack(out,axis=1)
    def pairs(self,wa,aa,wb,ab):
        x=(wa[None]*np.conj(wb))*self.inv[None]
        z=convolve1d(fft.ifft(fft.fft(x,self.pad,axis=2)*self.k[None],axis=2)[:,:,:self.n],self.ker,axis=1,mode='constant')
        with np.errstate(all='ignore'):r=np.clip(np.abs(z)**2/(aa[None]*ab),0,1)
        return self.block(r)

def arrays(f,m,v,rate):
    p=WORK/f'spatial25_cache_{rate}hz';p.mkdir(parents=True,exist_ok=True);out=p/f'{f}_{m}_{v}.npy'
    if not out.exists():
        X=np.stack([np.load(CACHE/f'{x.id}.npz')[f'{f}_{m}_{v}'] for x in P.itertuples()]);X=X if rate==25 else resample_poly(X,1,5,axis=2).astype(np.float32)
        tmp=out.with_suffix('.tmp.npy');np.save(tmp,X);tmp.replace(out)
    return out

def task(f,m,v,ch,rate,backend):
    t=time.monotonic();out=OUT/f'{backend}_{rate}Hz_{f}_{m}_{v}_ch{ch:02d}.npz'
    if out.exists():return (f,m,v,ch,'cached')
    X=np.load(WORK/f'spatial25_cache_{rate}hz/{f}_{m}_{v}.npy',mmap_mode='r')[:,ch];k=Kernel(rate,backend,X.shape[-1],BANDS[v]);good=GOOD[:,ch];wa={};aa={}
    for j in np.flatnonzero(good):wa[j],aa[j]=k.wave(X[j])
    M=np.full((len(k.names),46,46),np.nan,np.float32);sel=np.flatnonzero(good[B]);batch=8 if rate==5 else 2
    for i,a in enumerate(A):
        if not good[a]:continue
        for lo in range(0,len(sel),batch):
            jj=sel[lo:lo+batch];bb=B[jj];M[:,i,jj]=k.pairs(wa[a],aa[a],np.stack([wa[b] for b in bb]),np.stack([aa[b] for b in bb])).T
    assert np.all(np.isfinite(M)==(good[A,None]&good[B][None,:])[None,:,:])
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,wtc=M,names=np.array(k.names),band=np.array(k.band),rate=rate,backend=backend,dyads=P.dyad.to_numpy()[A].astype(str));tmp.replace(out)
    return f,m,v,ch,round(time.monotonic()-t,2)

def validate(rate,backend):
    """Batched vs reference coherence for one pair, for the full band (raw) and the 0.02-0.08 Hz band (sub08)."""
    out=[]
    for v in ('raw','sub08'):
        p=arrays('Comedy','hbo',v,rate);X=np.load(p,mmap_mode='r');k=Kernel(rate,backend,X.shape[-1],BANDS[v])
        a,b=A[0],B[0];ch=int(np.flatnonzero(GOOD[a]&GOOD[b])[0]);x=X[a,ch];y=X[b,ch];wa,aa=k.wave(x);wb,ab=k.wave(y)
        fast=k.pairs(wa,aa,wb[None],ab[None])[0]
        old=k.c.C.BAND;k.c.C.BAND=BANDS[v]
        try:r=k.c.wavelet_coherence(x.astype(float),y.astype(float),rate)[0]
        finally:k.c.C.BAND=old
        ref=k.c.window_z(r,rate).mean();err=abs(fast[0]-ref);assert err<2e-5,(v,fast[0],ref,err)
        print('VALIDATION',v,backend,rate,ch,fast.tolist(),'direct50',ref,'abs_error',err,flush=True)
        out.append(dict(version=v,band=str(BANDS[v]),rate=rate,backend=backend,channel=ch,fast50=fast[0],direct50=ref,abs_error=err))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--rate',type=int,choices=(25,),default=25);p.add_argument('--backend',choices=('official',),default='official');p.add_argument('--films',default=','.join(FILMS));p.add_argument('--markers',default=','.join(MARKERS));p.add_argument('--versions',default=','.join(VERSIONS));p.add_argument('--channels',default=','.join(map(str,range(24))));p.add_argument('--workers',type=int,default=2);p.add_argument('--validate-only',action='store_true');args=p.parse_args()
    result=validate(args.rate,args.backend);pd.DataFrame(result).to_csv(SPATIAL/f'WTC_Internal_Validation_{args.backend}_{args.rate}Hz.csv',index=False)
    if args.validate_only:return
    combinations=[(f,m,v) for f in args.films.split(',') for m in args.markers.split(',') for v in args.versions.split(',')]
    for f,m,v in combinations:arrays(f,m,v,args.rate)
    jobs=[(f,m,v,int(ch),args.rate,args.backend) for f,m,v in combinations for ch in args.channels.split(',')];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(task,*j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):print('DONE',i,'/',len(jobs),f.result(),'elapsed',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
