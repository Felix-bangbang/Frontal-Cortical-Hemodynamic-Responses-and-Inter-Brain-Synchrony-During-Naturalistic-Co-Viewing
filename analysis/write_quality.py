"""Channel quality per participant from the recordings: scalp coupling index of every channel (the worse of
its two wavelengths, on optical density before motion correction, as data.preprocess), its median, and
the number of channels kept (SCI >= C.SCI_MIN).

Writes results/quality.csv (one row per participant: id, group, role, latin, channels_kept, sci_median,
sci_<source>_<detector> for the 24 channels), the input of the signal-quality summaries and group
comparisons (Supplementary Table S16; Reviewer_Revision_25Hz_Handover/04_statistics).

    python write_quality.py
"""
import re

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.preprocessing.nirs import optical_density, scalp_coupling_index

import config as C
from data import list_participants


def quality(person):
    raw = mne.io.read_raw_snirf(str(person["path"]), preload=True, verbose="error")
    sci = scalp_coupling_index(optical_density(raw, verbose="error"), verbose="error")
    worse = np.minimum(sci[0::2], sci[1::2])                   # od channels come in wavelength pairs
    names = ["sci_{}_{}".format(*re.findall(r"\d+", n.split()[0])) for n in raw.ch_names[0::2]]
    return dict(id=person["id"], group=person["group"], role=person["role"], latin=person["latin"],
                channels_kept=int((worse >= C.SCI_MIN).sum()), sci_median=float(np.median(worse)), **dict(zip(names, worse)))


if __name__ == "__main__":
    rows = Parallel(n_jobs=-1)(delayed(quality)(p) for p in list_participants())
    out = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    out.to_csv(C.RESULTS / "quality.csv", index=False, float_format="%.17g")
    print(out[["channels_kept", "sci_median"]].describe().round(3).to_string())
