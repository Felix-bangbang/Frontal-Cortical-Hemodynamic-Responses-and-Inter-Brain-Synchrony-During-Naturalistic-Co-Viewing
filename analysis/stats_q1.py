"""Q1 pseudo-dyad ISC at 25 Hz (Table 1, Supplementary Tables S1 and S9), from the spatial module's ISC run
(../Reviewer_Revision_25Hz_Handover/02_spatial25/code/q1_spatial.py): one 92 x 92 channel-averaged ISC matrix per
film, chromophore and version (raw, GSR, PC1), its 20,000 intact-dyad bootstrap draws, and its Wilcoxon tests.

Adds, from the same matrices and draws: median participant ISC, matched rank-biserial r, the sign-flip p
(stats.signflip_p) and a descriptive pooled row per chromophore and version ('all films': each participant's
mean over the three films; its CI is the same mean over the saved bootstrap draws).

Writes results/q1_isc.csv.

    python stats_q1.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats as st

import config as C
from stats import sign_flips, signflip_p

Q1 = C.HERE.parent / "Reviewer_Revision_25Hz_Handover" / "02_spatial25" / "results"


def describe(person):
    ranks = st.rankdata(np.abs(person))
    return dict(n=len(person), mean_isc=person.mean(), median_isc=np.median(person), n_positive=int((person > 0).sum()),
                rank_biserial=(ranks[person > 0].sum() - ranks[person < 0].sum()) / ranks.sum())


if __name__ == "__main__":
    base = pd.read_csv(Q1 / "Q1_Spatial_25Hz_CI.csv")
    mats = np.load(Q1 / "Q1_Spatial_25Hz_matrices.npz")
    draws = np.load(Q1 / "Q1_Spatial_25Hz_bootstrap.npz")
    flips = sign_flips(len(mats["ids"]))
    rows = []
    for marker in ["hbo", "hbr"]:
        for version in ["raw", "gsr", "pc1"]:
            people = []
            for film in C.FILMS:
                M = mats[f"{film}_{marker}_{version}"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    person = np.nanmean(M, axis=1)
                people.append(person)
                b = base.query("film == @film and marker == @marker and version == @version").iloc[0]
                d = describe(person)
                assert abs(d["mean_isc"] - b.mean_isc) < 1e-9 and d["n_positive"] == b.n_positive
                assert abs(st.wilcoxon(person).pvalue - b.p_wilcoxon) <= 1e-9 * b.p_wilcoxon
                rows.append(dict(chromophore=marker, version=version, film=film, **d, ci_low=b.ci_low, ci_high=b.ci_high,
                                 p_wilcoxon=b.p_wilcoxon, q_fdr_3=b.q_fdr_3, p_signflip=signflip_p(M, flips)))
            person = np.mean(people, axis=0)
            pooled = np.mean([draws[f"{f}_{marker}_{version}"] for f in C.FILMS], axis=0)
            lo, hi = np.quantile(pooled, [.025, .975])
            rows.append(dict(chromophore=marker, version=version, film="all films", **describe(person), ci_low=lo, ci_high=hi))
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "q1_isc.csv", index=False, float_format="%.12g")
    print(out.query("version == 'raw'")[["chromophore", "film", "mean_isc", "ci_low", "ci_high", "median_isc", "n_positive",
                                         "rank_biserial", "q_fdr_3", "p_signflip"]].round(5).to_string(index=False))
