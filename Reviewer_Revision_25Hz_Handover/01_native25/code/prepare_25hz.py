#!/usr/bin/env python3
"""Recompute 25-Hz HbO/HbR source signals, motion regressors and residuals from all 92 original SNIRFs.

Same SCI (both wavelengths), OD -> TDDR -> MBLL (PPF 6) -> continuous 0.02-0.10Hz zero-phase Hamming FIR.
Each film is cut to the same common length as the repository analysis (data.load_films): for every
recording the film is round(duration x sampling rate) samples from its H marker, and every film is then
cut to the shortest of these over the 92 recordings (film_lengths(); written to metadata/film_lengths.json).
Motion correction in IMU-complete 88 subset: seven band-filtered predictors fit to whole ~599 s stimulus at 25 Hz.
All intermediate participant-level signals remain locally; omit them from any shared archive.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,time,argparse,traceback,h5py
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,mne
from mne.preprocessing.nirs import optical_density,scalp_coupling_index,temporal_derivative_distribution_repair,beer_lambert_law
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'metadata'
CACHE=ROOT/'cache';CACHE.mkdir(exist_ok=True)
PART=pd.read_csv(SOURCE/'participants_sorted.csv');META=pd.read_csv(SOURCE/'segment_metadata_new.csv')
FILMS=('Audio','Comedy','Horror');LATIN={1:['Comedy','Audio','Horror'],2:['Comedy','Horror','Audio'],3:['Horror','Comedy','Audio'],4:['Audio','Comedy','Horror'],5:['Horror','Audio','Comedy'],6:['Audio','Horror','Comedy']}
FS=25.;NCHAN=24
KEEP=pd.read_csv(SOURCE/'participants_motion_88.csv')
MOTION_ID=set(KEEP.id)

def film_lengths():
 """Common length (samples) of each film over all 92 recordings, as in the repository's data.load_films."""
 n={}
 for film in FILMS:
  per=[]
  for p in PART.itertuples():
   rec=META[(META.id==p.id)&(META.block==f'Film{LATIN[int(p.latin)].index(film)+1}')].iloc[0]
   per.append(int(round(rec.duration_s*rec.fs_original)))
  n[film]=min(per)
 return n

FILM_N=film_lengths()

def make_motion_pred(path,meta):
 with h5py.File(path,'r') as f:
  names={f[f'nirs/{k}/name'][()].decode():k for k in f['nirs'] if k.startswith('aux')}
  a=np.array([f[f'nirs/{names[n]}/dataTimeSeries'][()].ravel() for n in ('ACCEL_X','ACCEL_Y','ACCEL_Z')],float)
  g=np.array([f[f'nirs/{names[n]}/dataTimeSeries'][()].ravel() for n in ('GYRO_X','GYRO_Y','GYRO_Z')],float)
 assert np.std(a,axis=1).max()>=1e-9,(path,'flat accel but marked valid')
 moving=mne.filter.filter_data(a,FS,.5,None,method='fir',phase='zero',verbose='ERROR')
 accel=np.log(np.linalg.norm(moving,axis=0)+1e-4)
 gyro=np.log(np.linalg.norm(g-np.median(g,axis=1,keepdims=True),axis=0)+1e-2)
 fr=mne.filter.filter_data(np.vstack([a,accel,gyro]),FS,.02,.10,method='fir',fir_window='hamming',phase='zero',l_trans_bandwidth=.01,h_trans_bandwidth=.02,verbose='ERROR')
 lag=150
 return fr,lag

def job(k):
 p=PART.iloc[k];pid=p['id'];start=time.monotonic();role=p.role;path=ROOT/'raw'/f'{p.dyad}_{"215" if role=="A" else "330"}_{p.latin}.snirf'
 out=CACHE/'people'/f'{pid}.npz';out.parent.mkdir(exist_ok=True)
 if out.exists():return pid,0
 raw=mne.io.read_raw_snirf(str(path),preload=True,verbose='ERROR');fs=float(raw.info['sfreq'])
 assert abs(fs-FS)<0.01,(pid,fs)
 od=optical_density(raw,verbose='ERROR')
 sci=scalp_coupling_index(od,verbose='ERROR')
 od=temporal_derivative_distribution_repair(od,verbose='ERROR')
 hb=beer_lambert_law(od,ppf=6)
 hb.filter(.02,.10,method='fir',fir_window='hamming',phase='zero',l_trans_bandwidth=.01,h_trans_bandwidth=.02,verbose='ERROR')
 arr=hb.get_data()
 hbo=np.array([i for i,n in enumerate(hb.ch_names) if n.endswith('hbo')]);hbr=hbo+1
 assert len(hbo)==NCHAN,(pid,len(hbo))
 assert all(hb.ch_names[j+1].endswith('hbr') and hb.ch_names[j+1].split()[0]==hb.ch_names[j].split()[0] for j in hbo),(pid,'HbO/HbR channel order')
 good=np.array([min(sci[2*j],sci[2*j+1])>=.70 for j in range(len(hbo))])
 source_good=np.load(SOURCE/'good_92x24.npy')[k]
 assert np.array_equal(good,source_good),(pid,'SCI mismatch')
 dat={};pred=None
 if pid in MOTION_ID:pred,lag=make_motion_pred(path,p)
 for film in FILMS:
  block=f'Film{LATIN[int(p.latin)].index(film)+1}'
  record=META[(META.id==pid)&(META.block==block)].iloc[0]
  N=FILM_N[film];lo=int(round(record.start_s*fs));hi=lo+N
  assert hi<=arr.shape[1],(pid,film,lo,hi,arr.shape)
  for marker,ids in (('hbo',hbo),('hbr',hbr)):
   sig=arr[ids,lo:hi].astype(np.float32)
   dat[f'{film}_{marker}']=sig
   if pred is not None:
    R=np.vstack([pred[:,lo:hi],pred[3:5,lo-lag:hi-lag]]).T
    assert R.shape==(N,7)
    X=np.column_stack([np.ones(N),R]);coef=np.linalg.lstsq(X,sig[good].T,rcond=None)[0]
    res=np.full(sig.shape,np.nan,np.float32);res[good]=(sig[good]-(X@coef).T).astype(np.float32)
    dat[f'{film}_{marker}_clean']=res
 tmp=out.with_suffix(".tmp.npz")
 np.savez_compressed(tmp,good=good,**dat);os.replace(tmp,out)
 return pid,round(time.monotonic()-start,1)

def combine():
 for marker in ('hbo','hbr'):
  for film in FILMS:
   rawfile=CACHE/f'{film}_{marker}_92.npy';clnfile=CACHE/f'{film}_{marker}_clean_88.npy'
   if not rawfile.exists():
    tmp=rawfile.with_suffix(".tmp.npy")
    mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(92,NCHAN,FILM_N[film]))
    for i,p in enumerate(PART.itertuples()):
     with np.load(CACHE/'people'/f'{p.id}.npz') as z:mm[i]=z[f'{film}_{marker}']
    del mm;os.replace(tmp,rawfile)
   if not clnfile.exists():
    tmp=clnfile.with_suffix(".tmp.npy")
    mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(88,NCHAN,FILM_N[film]))
    for i,p in enumerate(KEEP.itertuples()):
     with np.load(CACHE/'people'/f'{p.id}.npz') as z:mm[i]=z[f'{film}_{marker}_clean']
    del mm;os.replace(tmp,clnfile)
   print('READY',film,marker,'raw92',round(rawfile.stat().st_size/1e6,1),'clean88',round(clnfile.stat().st_size/1e6,1),flush=True)
 np.save(CACHE/'good_92x24.npy',np.load(SOURCE/'good_92x24.npy'))
 idx=[int(PART.index[PART.id==pid][0]) for pid in KEEP.id];np.save(CACHE/'good_88x24.npy',np.load(SOURCE/'good_92x24.npy')[idx])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--combine-only',action='store_true')
 args=ap.parse_args();start=time.monotonic()
 import json;(SOURCE/'film_lengths.json').write_text(json.dumps(FILM_N));print('FILM LENGTHS',FILM_N,flush=True)
 if not args.combine_only:
  ids=list(range(len(PART)))[:args.limit or None]
  pend=[j for j in ids if not (CACHE/'people'/f'{PART.iloc[j].id}.npz').exists()]
  print('PREP PENDING',len(pend),'OUT OF',len(PART),flush=True)
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
   futures={pool.submit(job,k):k for k in pend}
   for n,f in enumerate(as_completed(futures),1):
    try:
     res=f.result();print('PREP',n,'/',len(pend),res,'elapsed',round(time.monotonic()-start,1),flush=True)
    except Exception: print('FAILED',futures[f]);traceback.print_exception(f.exception());raise
 if (CACHE/'people').exists() and len(list((CACHE/'people').glob('*.npz')))==92:
  combine()
 print('PREP FINISHED sec',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
