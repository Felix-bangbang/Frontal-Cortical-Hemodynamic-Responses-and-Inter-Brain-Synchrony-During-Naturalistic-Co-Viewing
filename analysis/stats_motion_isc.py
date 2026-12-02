"""Q1 motion control at 25 Hz (Supplementary Tables S6 and S12): pseudo-dyad ISC of unchanged and
own-motion-regressed HbO and HbR in the 44 dyads with working IMUs, from run_motion_isc.py.

Per film and version: participant means of pairwise ISC; two-tailed Wilcoxon signed-rank test against 0;
sign-flip check (stats.signflip_p); FDR over the 3 films within chromophore and version; 95% percentile CI
from 20,000 intact-dyad resamples stratified by friend / stranger (partners stay together; the ISC
matrix is rebuilt from the drawn participants, self and partner pairs excluded).

Reads results/isc_motion_hbo.npz and isc_motion_hbr.npz. Writes results/motion_isc.csv.

    python stats_motion_isc.py
"""
import warnings

import numpy as np
import pandas as pd

import config as C
from stats import fdr, isc_row, sign_flips

N_BOOT = 20000
rng = np.random.default_rng([C.PERM_SEED, 2])


def draws(groups):
    """N_BOOT x n index arrays: resample within each group, preserving group sizes."""
    groups = np.asarray(groups)
    out = np.empty((N_BOOT, len(groups)), int)
    for g in np.unique(groups):
        where = np.flatnonzero(groups == g)
        out[:, where] = rng.choice(where, size=(N_BOOT, len(where)))
    return out


def isc_ci(M, ids):
    """Mean participant ISC and its 95% percentile interval over intact-dyad resamples."""
    dyad = np.array([i.rsplit("_", 1)[0] for i in ids])
    dyads = np.unique(dyad)
    members = np.array([np.flatnonzero(dyad == d) for d in dyads])        # dyads x 2
    stat = lambda S: np.nanmean(np.nanmean(S, axis=1))
    boot = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in draws([x.split("_")[0] for x in dyads]):
            idx = members[d].ravel()
            boot.append(stat(M[np.ix_(idx, idx)]))
        return stat(M), np.nanpercentile(boot, [2.5, 97.5])


if __name__ == "__main__":
    rows = []
    for chrom in ["hbo", "hbr"]:
        mats = np.load(C.RESULTS / f"isc_motion_{chrom}.npz")
        ids = list(mats["ids"])
        flips = sign_flips(len(ids))
        for version, label in [("unchanged", "unchanged"), ("cleaned", "own motion regressed out")]:
            part = []
            for film in C.FILMS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN cells are expected
                    M = np.nanmean(mats[f"{film}_{version}"], axis=0)
                est, (lo, hi) = isc_ci(M, ids)
                row = dict(chromophore={"hbo": "HbO", "hbr": "HbR"}[chrom], version=label, film=film, **isc_row(M, flips))
                assert abs(row["isc"] - est) < 1e-12
                part.append(dict(row, ci_low=lo, ci_high=hi))
            for row, q in zip(part, fdr([r["p"] for r in part])):
                row["p_fdr"] = q
            rows += part
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "motion_isc.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["chromophore", "version", "film", "n", "isc", "ci_low", "ci_high", "n_positive", "p_fdr", "p_signflip"]]
          .to_string(index=False))
