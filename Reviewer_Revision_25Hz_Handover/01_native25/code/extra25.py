#!/usr/bin/env python3
"""Native-rate add-on for Q4, matched rest/talk blocks and dyadic IMU coherence.
Prepared for local execution; official CWT path not executed in authoring environment.
Return matrices rather than individual time series. All phase cells use full 25 Hz.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy import fft
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache'; META=ROOT/'metadata'; OUT=ROOT/'extra25_channels'; RES=ROOT/'extra25_results'
P=pd.read_csv(META/'participants_sorted.csv'); Q=pd.read_csv(META/'participants_motion_88.csv')
M=pd.read_csv(META/'segment_metadata_new.csv'); GOOD=np.load(META/'good_92x24.npy')
FILMS=('Audio','Comedy','Horror'); BLOCKS=('Rest1','Film1','Talk1','Film2','Talk2','Film3','Rest2')
MARKERS=('hbo','hbr'); VERSIONS=('raw92','clean88'); FS=25.; TRIMS=(0,30,60,120)
FEATURES=('resultant_x','resultant_y','in_phase','anti_phase','a_leads','b_leads','lag_s')+tuple(f'hist_{i:02d}' for i in range(12))

def group_info(v):
    p=P if v=='raw92' else Q
    g=GOOD if v=='raw92' else GOOD[[P.index[P.id==i][0] for i in p.id]]
    a=np.flatnonzero(p.role=='A'); b=np.flatnonzero(p.role=='B')
    assert len(a)==len(b) and np.array_equal(p.dyad.to_numpy()[a],p.dyad.to_numpy()[b])
    return p,g,a,b

def atomic(path, **data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as fh: np.savez_compressed(fh,**data)
    os.replace(tmp,path)

def prepare_one(k,kind):
    from prepare_25hz import make_motion_pred, LATIN, FILM_N
    import mne
    from mne.preprocessing.nirs import optical_density, scalp_coupling_index, temporal_derivative_distribution_repair, beer_lambert_law
    p=(P if kind=='rest' else Q).iloc[k]; pid=p.id
    dest=CACHE/f'extra_{kind}_people'/f'{pid}.npz'
    if dest.exists(): return pid
    path=ROOT/'raw'/f'{p.dyad}_{"215" if p.role=="A" else "330"}_{p.latin}.snirf'
    fs=float(M[M.id==pid].fs_original.iloc[0]); assert abs(fs-FS)<.01
    result={}
    if kind=='motion':
        fr,lag=make_motion_pred(path,p)
        for film in FILMS:
            rec=M[(M.id==pid)&(M.block==f'Film{LATIN[int(p.latin)].index(film)+1}')].iloc[0]
            n=FILM_N[film]; lo=round(rec.start_s*fs); x=fr[:,lo:lo+n]; assert x.shape==(5,n)
            result[film]=x.astype(np.float32)
    else:
        raw=mne.io.read_raw_snirf(str(path),preload=True,verbose='ERROR'); fs=float(raw.info['sfreq'])
        od=optical_density(raw,verbose='ERROR'); sci=scalp_coupling_index(od,verbose='ERROR')
        hb=beer_lambert_law(temporal_derivative_distribution_repair(od,verbose='ERROR'),ppf=6)
        hb.filter(.02,.10,method='fir',fir_window='hamming',phase='zero',l_trans_bandwidth=.01,h_trans_bandwidth=.02,verbose='ERROR')
        ix=np.flatnonzero([s.endswith('hbo') for s in hb.ch_names]); assert len(ix)==24 and all(hb.ch_names[j+1].endswith('hbr') for j in ix)
        good=np.array([min(sci[2*j],sci[2*j+1])>=.70 for j in range(24)])
        assert np.array_equal(good,GOOD[k]),(pid,'SCI mismatch')
        signal=hb.get_data()
        for block in BLOCKS:
            rec=M[(M.id==pid)&(M.block==block)].iloc[0]
            lo=round(rec.start_s*fs); hi=min(signal.shape[1],round(rec.stop_s*fs)); assert hi-lo>=6250,(pid,block,hi-lo)
            start=lo+(hi-lo-6250)//2
            for mark,ids in [('hbo',ix),('hbr',ix+1)]: result[f'{block}_{mark}']=signal[ids,start:start+6250].astype(np.float32)
    atomic(dest,**result); return pid

def prepare(kind,workers):
    people=P if kind=='rest' else Q
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(prepare_one,k,kind) for k in range(len(people))]
        for i,f in enumerate(as_completed(jobs),1): print('PREP',kind,i,len(jobs),f.result(),flush=True)
    keys=[f'{b}_{m}' for b in BLOCKS for m in MARKERS] if kind=='rest' else FILMS
    for key in keys:
        dest=CACHE/f'extra_{kind}_{key}.npy'
        if dest.exists(): continue
        from prepare_25hz import FILM_N
        shape=(len(people),24,6250) if kind=='rest' else (len(people),5,FILM_N[key])
        tmp=dest.with_suffix('.tmp.npy'); arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=shape)
        for i,p in enumerate(people.itertuples()):
            with np.load(CACHE/f'extra_{kind}_people/{p.id}.npz') as z: arr[i]=z[key]
        del arr; os.replace(tmp,dest)

class Kernel:
    def __init__(self,n):
        from importlib.metadata import version
        import pywt, coherence
        if version('PyWavelets')!='1.8.0' or pywt.__version__!='1.8.0' or 'site-packages' not in str(Path(pywt.__file__).resolve()): raise RuntimeError('Genuine PyWavelets 1.8.0 required')
        self.pywt=pywt;self.c=coherence;self.n=n;self.s=coherence.scales(FS);self.inv=(1/self.s)[:,None].astype(np.float32)
        sig=self.s/(coherence.OMEGA0/(2*np.pi))/coherence.FOURIER_FACTOR
        self.pad=fft.next_fast_len(n+int(4*sig.max())+1)
        self.gauss=np.exp(-.5*np.outer(sig**2,(2*np.pi*fft.fftfreq(self.pad))**2)).astype(np.float32)
        steps=.6/(2*np.log2(self.s[-1]/self.s[0])/(len(self.s)-1));w=np.r_[steps%1,np.ones(2*round(steps)-1),steps%1];self.w=(w/w.sum()).astype(np.float32)
        self.ok=np.minimum(np.arange(n),n-1-np.arange(n))[None,:]>=np.sqrt(2)*self.s[:,None]
        self.period=self.s/(coherence.OMEGA0/(2*np.pi)*FS)
    def smooth(self,x): return convolve1d(fft.ifft(fft.fft(x,self.pad,axis=-1)*self.gauss,axis=-1)[...,:self.n],self.w,axis=-2,mode='constant')
    def wave(self,x):
        w=self.pywt.cwt(x.astype(float),self.s,self.c.WAVELET,method='fft')[0].astype(np.complex64)
        return w,self.smooth(self.inv*np.abs(w)**2).real
    def cross(self,a,aa,b,bb):
        z=self.smooth(self.inv*a*np.conj(b))
        with np.errstate(all='ignore'): r=np.clip(np.abs(z)**2/(aa*bb),0,1)
        r=np.where(self.ok,r,np.nan);ph=np.where(self.ok,np.angle(z),np.nan)
        assert np.isfinite(r[self.ok]).all()
        return r,ph
    def summarize(self,r,ph,kind):
        if kind=='phase':
            d=self.c.phase_summary(r,ph,self.period)
            return np.r_[[d[k] for k in FEATURES[:7]],d['hist']]
        vals=self.c.window_z(r,FS);starts=np.arange(len(vals))*int(FS);trims=TRIMS if kind=='motion' else (0,)
        return np.array([vals[(starts>=tr*FS)&(starts+50*FS<=self.n-tr*FS)].mean() for tr in trims])
    def validate(self,x,y,kind):
        a,aa=self.wave(x);b,bb=self.wave(y);r,p=self.cross(a,aa,b,bb);got=self.summarize(r,p,kind)
        rr,pp,period=self.c.wavelet_coherence(x.astype(float),y.astype(float),FS);want=self.summarize(rr,pp,kind)
        err=float(np.max(np.abs(got-want)));assert err<5e-5,(kind,err);return err

def spec(kind):
    if kind=='phase':return [(f,m,v,ch) for f in FILMS for m in MARKERS for v in VERSIONS for ch in range(24)]
    if kind=='rest':return [(b,m,'raw92',ch) for b in BLOCKS for m in MARKERS for ch in range(24)]
    return [(f,'imu','clean88',ch) for f in FILMS for ch in range(5)]

def input_array(kind,block,marker,version):
    if kind=='phase':p=CACHE/f'{block}_{marker}_{"92" if version=="raw92" else "clean_88"}.npy'
    elif kind=='rest':p=CACHE/f'extra_rest_{block}_{marker}.npy'
    else:p=CACHE/f'extra_motion_{block}.npy'
    return np.load(p,mmap_mode='r')

def file_path(kind,block,marker,version,ch):return OUT/f'{kind}_{block}_{marker}_{version}_ch{ch:02d}.npz'

def verify_file(path,expected,nfeat,dyads,kind):
    with np.load(path,allow_pickle=False) as z:
        a=z['matrix'];assert a.shape==(nfeat,*expected.shape) and np.array_equal(np.isfinite(a),np.broadcast_to(expected,a.shape))
        assert np.array_equal(z['dyads'],dyads) and z['rate'].item()==25 and z['backend'].item()=='official_PyWavelets_1.8.0'
        if kind=='phase':assert tuple(z['features'])==FEATURES
        return a

def task(kind,block,marker,version,ch):
    p,g,A,B=group_info(version);g=np.ones(len(p),bool) if kind=='motion' else g[:,ch];D=p.dyad.to_numpy(dtype=str)[A]
    expected=g[A,None]&g[None,B]; nf=len(FEATURES) if kind=='phase' else (4 if kind=='motion' else 1)
    dest=file_path(kind,block,marker,version,ch)
    if dest.exists():verify_file(dest,expected,nf,D,kind);return str(dest),'cached'
    t=time.monotonic();X=input_array(kind,block,marker,version)[:,ch];k=Kernel(X.shape[-1]);a0,b0=np.flatnonzero(g[A])[0],np.flatnonzero(g[B])[0]
    err=k.validate(X[A[a0]],X[B[b0]],kind)
    # Keep only B wavelets in memory, calculate A wavelets one row at a time.
    Bcache={j:k.wave(X[B[j]]) for j in np.flatnonzero(g[B])}; out=np.full((nf,len(A),len(B)),np.nan,np.float32)
    for i in np.flatnonzero(g[A]):
        a,aa=k.wave(X[A[i]])
        for j,(b,bb) in Bcache.items():
            r,ph=k.cross(a,aa,b,bb);out[:,i,j]=k.summarize(r,ph,kind)
    assert np.array_equal(np.isfinite(out),np.broadcast_to(expected,out.shape))
    names=FEATURES if kind=='phase' else ([f'trim_{t}' for t in TRIMS] if kind=='motion' else ['full_50s'])
    atomic(dest,matrix=out,dyads=D,features=np.asarray(names),rate=25,backend='official_PyWavelets_1.8.0',reference_max_abs_error=err)
    return str(dest),round(time.monotonic()-t,1)

def merge(kind):
    RES.mkdir(exist_ok=True);missing=[str(file_path(kind,*x)) for x in spec(kind) if not file_path(kind,*x).exists()]
    if missing:raise RuntimeError(f'{kind}: {len(missing)} missing files; first: {missing[0]}')
    combos=sorted(set(x[:3] for x in spec(kind)))
    for block,marker,version in combos:
        p,g,A,B=group_info(version);D=p.dyad.to_numpy(dtype=str)[A];nf=len(FEATURES) if kind=='phase' else (4 if kind=='motion' else 1)
        total=np.zeros((nf,len(A),len(B)));count=np.zeros((len(A),len(B)),int)
        for ch in range(5 if kind=='motion' else 24):
            expected=np.ones_like(count,bool) if kind=='motion' else g[A,ch,None]&g[None,B,ch]
            z=verify_file(file_path(kind,block,marker,version,ch),expected,nf,D,kind);total+=np.nan_to_num(z);count+=expected
        assert count.min()>0
        names=FEATURES if kind=='phase' else ([f'trim_{t}' for t in TRIMS] if kind=='motion' else ['full_50s'])
        atomic(RES/f'{kind}_{block}_{marker}_{version}_25Hz.npz',matrix=total/count[None],channel_count=count,dyads=D,features=np.asarray(names),rate=25,backend='official_PyWavelets_1.8.0')
    print('COMPLETE',kind,len(spec(kind)),'channel files',len(combos),'summary matrices')

def main():
    pa=argparse.ArgumentParser();pa.add_argument('action',choices=['prepare','compute','merge']);pa.add_argument('--kind',choices=['rest','phase','motion'],required=True);pa.add_argument('--workers',type=int,default=1);pa.add_argument('--blocks',default='all');pa.add_argument('--markers',default='all');pa.add_argument('--versions',default='all');pa.add_argument('--channels',default='all');a=pa.parse_args()
    from check_environment import ROOT as _verified
    if a.action=='prepare':
        if a.kind=='phase':raise ValueError('Phase uses prepare_25hz.py native-rate cache')
        prepare(a.kind,a.workers);return
    if a.action=='merge':merge(a.kind);return
    selectors=[a.blocks,a.markers,a.versions,a.channels]
    jobs=[x for x in spec(a.kind) if all(s=='all' or str(y) in s.split(',') for s,y in zip(selectors,x))]
    assert jobs,'No selected tasks'; print('TASKS',a.kind,len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,max_tasks_per_child=1) as pool:
        fs=[pool.submit(task,a.kind,*x) for x in jobs]
        for i,f in enumerate(as_completed(fs),1):print('DONE',i,len(jobs),f.result(),flush=True)
if __name__=='__main__': main()
