"""Shared test helpers for the participant-level ISC statistics.

fdr          Benjamini-Hochberg adjusted p (NaN kept)
sign_flips   random +1 / -1 per participant (own generator, seed C.PERM_SEED, 1)
signflip_p   two-tailed sign-flip p for the mean of a participants x participants matrix of pair values
isc_row      participant means of pairwise ISC: mean, median, n positive, Wilcoxon signed-rank test,
             matched rank-biserial r and the sign-flip p
"""
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

import config as C


def fdr(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def sign_flips(n_people):
    """Random +1 / -1 for every participant, N_PERMUTATIONS times, from its own generator."""
    return np.random.default_rng([C.PERM_SEED, 1]).choice([-1.0, 1.0], size=(C.N_PERMUTATIONS, n_people))


def signflip_p(M, flips):
    """Two-tailed sign-flip p for the mean of a symmetric participants x participants matrix of
    pair values (NaN = left out). Each participant gets a sign; pair (i, j) is multiplied by both."""
    valid = ~np.isnan(M)
    filled = np.where(valid, M, 0.0)
    observed = filled.sum()
    null = np.einsum("ni,ni->n", flips @ filled, flips)
    return (1 + np.sum(np.abs(null) >= abs(observed))) / (len(flips) + 1)


def isc_row(M, flips):
    """Group statistics for one participants x participants matrix of pairwise Fisher z."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # all-NaN rows are expected
        means = np.nanmean(M, axis=1)
    means = means[~np.isnan(means)]
    w = stats.wilcoxon(means)
    ranks = stats.rankdata(np.abs(means))
    effect = (ranks[means > 0].sum() - ranks[means < 0].sum()) / ranks.sum()   # matched rank-biserial r
    return dict(n=len(means), isc=means.mean(), isc_median=np.median(means),
                isc_r=np.tanh(means.mean()), n_positive=int((means > 0).sum()), w=w.statistic, rank_biserial=effect,
                p=w.pvalue, p_signflip=signflip_p(M, flips))
