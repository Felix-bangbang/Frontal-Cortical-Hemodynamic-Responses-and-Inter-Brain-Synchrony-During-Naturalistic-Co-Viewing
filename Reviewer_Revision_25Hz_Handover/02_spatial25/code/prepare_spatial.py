#!/usr/bin/env python3
"""Prepare original 25-Hz stimulus arrays, SCI/TDDR/MBLL/FIR, then within-person spatial projection.
GSR: OLS projection onto mean of SCI-passing centered channels. PC1: remove first covariance PC.
Each condition and haemoglobin separately. Participant-level caches are never distributed.
Sub-band (sub08): the same continuous haemoglobin signal filtered 0.02-0.08 Hz instead of 0.02-0.10 Hz
(zero-phase Hamming FIR, transition bands .01 Hz on both sides: -6 dB at .015 and .085 Hz, stop band
from .09 Hz), to exclude Mayer-wave-range activity (~0.1 Hz) before the wavelet analysis; centred like raw.
Each film is cut to the repository's common length (film_lengths(), as data.load_films).
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,mne
from mne.preprocessing.nirs import optical_density,scalp_coupling_index,temporal_derivative_distribution_repair,beer_lambert_law
from extract_snirf import extract
from config import FILMS,LATIN
ROOT=Path(__file__).resolve().parents[1];CACHE=ROOT/'cache';CACHE.mkdir(exist_ok=True)
PART=pd.read_csv(ROOT/'metadata/participants_sorted.csv');META=pd.read_csv(ROOT/'metadata/segment_metadata_new.csv');GOOD=np.load(ROOT/'metadata/good_92x24.npy')
FS=25.;CHANNELS=24

def film_lengths():
    """Common length (samples) of each film over all 92 recordings, as in the repository's data.load_films."""
    n={}
    for film in FILMS:
        per=[int(round(r.duration_s*r.fs_original)) for p in PART.itertuples()
             for r in [META[(META.id==p.id)&(META.block==f'Film{LATIN[int(p.latin)].index(film)+1}')].iloc[0]]]
        n[film]=min(per)
    return n

FILM_N=film_lengths()

def spatial(sig,good):
    x=np.asarray(sig[good],dtype=np.float64); x=x-x.mean(axis=1,keepdims=True)
    g=x.mean(axis=0);gss=g@g;assert gss>0
    beta=x@g/gss;gsr=x-beta[:,None]*g
    eig,V=np.linalg.eigh(x@x.T);u=V[:,-1];pc=u@x;pca=x-u[:,None]*pc
    ss=np.sum(x*x);assert ss>0 and np.isfinite(ss)
    assert np.linalg.norm(gsr@g)/(np.linalg.norm(gsr)*np.linalg.norm(g))<1e-8
    assert np.linalg.norm(u@pca)/np.linalg.norm(pca)<1e-8
    def embed(y):
        result=np.full(sig.shape,np.nan,np.float32);result[good]=y;return result
    return embed(x),embed(gsr),embed(pca),float(1-np.sum(gsr*gsr)/ss),float(eig[-1]/eig.sum())

def one(k):
    p=PART.iloc[k];pid=p.id;out=CACHE/f'{pid}.npz';t=time.monotonic()
    if out.exists():return pid,0
    path=ROOT/'raw'/f'{p.dyad}_{"215" if p.role=="A" else "330"}_{p.latin}.snirf'
    raw=mne.io.read_raw_snirf(str(path),preload=True,verbose='ERROR');fs=float(raw.info['sfreq']);assert abs(fs-FS)<.01
    od=optical_density(raw,verbose='ERROR');sci=scalp_coupling_index(od,verbose='ERROR');od=temporal_derivative_distribution_repair(od,verbose='ERROR')
    hb=beer_lambert_law(od,ppf=6)
    hb08=hb.copy().filter(.02,.08,method='fir',fir_window='hamming',phase='zero',l_trans_bandwidth=.01,h_trans_bandwidth=.01,verbose='ERROR')
    hb.filter(.02,.10,method='fir',fir_window='hamming',phase='zero',l_trans_bandwidth=.01,h_trans_bandwidth=.02,verbose='ERROR')
    hbo=np.flatnonzero([x.endswith('hbo') for x in hb.ch_names]);hbr=hbo+1
    assert len(hbo)==CHANNELS and all(hb.ch_names[i].endswith('hbr') for i in hbr)
    good=np.array([min(sci[2*j],sci[2*j+1])>=.70 for j in range(CHANNELS)])
    assert np.array_equal(good,GOOD[k]), (pid,'SCI mismatch')
    arr=hb.get_data();arr08=hb08.get_data();d={'good':good,'fs':fs};var=[]
    for f in FILMS:
        block=f'Film{LATIN[int(p.latin)].index(f)+1}';m=META[(META.id==pid)&(META.block==block)].iloc[0];lo=round(m.start_s*fs);hi=lo+FILM_N[f];assert hi<=arr.shape[1]
        for marker,idx in [('hbo',hbo),('hbr',hbr)]:
            r,g,pc,v1,v2=spatial(arr[idx,lo:hi],good)
            for s,x in [('raw',r),('gsr',g),('pc1',pc)]:d[f'{f}_{marker}_{s}']=x
            sub=np.full(r.shape,np.nan,np.float32);seg=arr08[idx,lo:hi][good];sub[good]=seg-seg.mean(axis=1,keepdims=True)
            d[f'{f}_{marker}_sub08']=sub
            var.append([v1,v2])
    d['fraction_removed']=np.array(var)
    tmp=out.with_suffix('.tmp.npz');np.savez(tmp,**d);tmp.replace(out)
    return pid,round(time.monotonic()-t,2)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--zip-dir',type=Path,required=True);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--limit',type=int,default=0);args=ap.parse_args()
    if len(list((ROOT/'raw').glob('*.snirf')))!=92:extract(args.zip_dir,ROOT/'raw')
    todo=[i for i,p in enumerate(PART.itertuples()) if not (CACHE/f'{p.id}.npz').exists()][:args.limit or None];t=time.monotonic()
    print('PENDING',len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,i) for i in todo]
        for i,f in enumerate(as_completed(futures),1): print('READY',i,'/',len(todo),f.result(),round(time.monotonic()-t,1),flush=True)
    print('CACHED',sum((CACHE/f'{p.id}.npz').exists() for p in PART.itertuples()),'/92')
if __name__=='__main__': main()
