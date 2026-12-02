#!/usr/bin/env python3
"""Refuse to label a calculation 'official PyWavelets 25Hz' without the real package."""
import sys, json
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
ROOT=Path(__file__).resolve().parents[1]
try:
    import pywt
    ver=version('PyWavelets')
except (ImportError, PackageNotFoundError) as ex:
    raise SystemExit('BLOCKED: genuine PyWavelets package unavailable. Install PyWavelets==1.8.0 on Python 3.12. No fallback is accepted.') from ex
if ver!='1.8.0':raise SystemExit(f'BLOCKED: expected PyWavelets==1.8.0, found {ver}')
if not getattr(pywt,'__file__',None):raise SystemExit('BLOCKED: pywt import location unverified')
if 'site-packages' not in str(Path(pywt.__file__).resolve()):
    raise SystemExit(f'BLOCKED: unexpected pywt import path: {pywt.__file__}')
import numpy, scipy, pandas, mne
recs={'python':sys.version,'PyWavelets':ver,'pywt_path':str(Path(pywt.__file__).resolve()),
      'numpy':numpy.__version__,'scipy':scipy.__version__,'pandas':pandas.__version__,
      'mne':mne.__version__,'acquisition_Hz':25,'analysis_Hz':25,
      'official_CWT_import_verified':True}
output=ROOT/'status';output.mkdir(exist_ok=True)
(output/'environment_verified.json').write_text(json.dumps(recs,indent=2))
print(json.dumps(recs,indent=2))
