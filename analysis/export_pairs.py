"""Pair-level tables of the 25 Hz outputs: one row per pair, readable without NumPy. The statistics read the
.npz matrices directly; these CSVs hold the same values (checked on writing, to 1e-11).

Writes results/pairs/:
  wtc_pairs.csv       every A x B pair (46 x 46 for raw92, 44 x 44 for clean88), film, HbO/HbR and boundary
                      trim (0, 30, 60, 120 s): channel-averaged absolute WTC (Fisher z) and number of shared
                      channels. version raw92 = unchanged; clean88 = each participant's own motion regressed out
  motion_pairs.csv    the 44 x 44 IMU dyads per film and trim: unchanged WTC, own-motion-regressed WTC, motion
                      coherence (mean of the five IMU features) and the motion-coupling-adjusted WTC
                      (unchanged - slope x (motion - mean motion), one slope per film, trim and chromophore)
  phase_pairs.csv     every A x B pair, film, HbO/HbR and version (0 s): coherence-weighted phase features
                      (resultant x / y, mean phase angle, phase consistency, in-phase / anti-phase / A-leads /
                      B-leads shares, mean lag, 12-bin histogram)
  wtc_channels.csv    every A x B pair, film, HbO/HbR, version and channel (0 s): absolute WTC (NaN where the
                      channel failed SCI in either participant)
  spatial_pairs.csv   every A x B pair, film and HbO/HbR for the spatial and frequency checks (raw, GSR, PC1,
                      0.02-0.08 Hz at 50 s; raw at 100 s, 150 s and whole block)
  block_pairs.csv     every A x B pair and HbO/HbR for the central 250 s of each rest, free-interaction and
                      stimulus-position block (Rest1, Film1, Talk1, Film2, Talk2, Film3, Rest2)
  isc_pairs.csv       every pair of participants (other than real partners) for pseudo-dyad ISC: 92 participants
                      (raw, GSR, PC1) and the 44 IMU dyads (unchanged, own motion regressed out), channel average

    python export_pairs.py
"""
import warnings

import numpy as np
import pandas as pd

import config as C

N25 = C.NATIVE25
SPATIAL = C.HERE.parent / "Reviewer_Revision_25Hz_Handover" / "02_spatial25" / "results"
OUT = C.RESULTS / "pairs"
TRIMS = [0, 30, 60, 120]
MARKERS = {"hbo": "HbO", "hbr": "HbR"}
FMT = "%.12g"


def ab_frame(dyads):
    """Long index of every A x B pair: A participant (rows) and B participant (columns) of each dyad."""
    d = np.asarray(dyads, str)
    a, b = np.meshgrid(d, d, indexing="ij")
    return pd.DataFrame(dict(a_dyad=a.ravel(), b_dyad=b.ravel(), kind=np.where(a.ravel() == b.ravel(), "real", "pseudo"),
                             a_group=[x.split("_")[0] for x in a.ravel()], b_group=[x.split("_")[0] for x in b.ravel()]))


def write(name, frame, checks):
    """Write a table and check that every matrix can be read back from it."""
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, float_format=FMT)
    back = pd.read_csv(OUT / name)
    worst = 0.0
    for sel, col, M in checks:
        v = back.loc[sel(back), col].to_numpy(float)
        assert v.size == M.size, (name, col)
        worst = max(worst, float(np.nanmax(np.abs(v - M.ravel()), initial=0)))
        assert np.array_equal(np.isnan(v), np.isnan(M.ravel()))
    assert worst < 1e-11, (name, worst)
    print(f"{name}: {len(frame):,} rows, largest read-back difference {worst:.1e}")


def official(version, marker, film):
    with np.load(N25 / f"official_results/{version}_{marker}_{film}_matrix_25Hz.npz", allow_pickle=True) as z:
        return z["wtc"], z["channels"], z["dyads"].astype(str)


def extra(name):
    with np.load(N25 / "extra25_results" / name, allow_pickle=True) as z:
        return z["matrix"], z["dyads"].astype(str), [str(f) for f in z["features"]]


if __name__ == "__main__":
    # ---- wtc_pairs.csv -------------------------------------------------------------------------
    parts, checks = [], []
    for version in ["raw92", "clean88"]:
        for m, label in MARKERS.items():
            for film in C.FILMS:
                wtc, counts, dyads = official(version, m, film)
                base = ab_frame(dyads)
                for i, t in enumerate(TRIMS):
                    parts.append(base.assign(film=film, chromophore=label, version=version, trim_s=t,
                                             n_channels=counts[i].ravel(), wtc=wtc[i].ravel()))
                    checks.append((lambda b, v=version, l=label, f=film, t=t: (b.version == v) & (b.chromophore == l)
                                   & (b.film == f) & (b.trim_s == t), "wtc", wtc[i]))
    cols = ["film", "chromophore", "version", "trim_s", "a_dyad", "b_dyad", "kind", "a_group", "b_group", "n_channels", "wtc"]
    write("wtc_pairs.csv", pd.concat(parts)[cols], checks)

    # ---- motion_pairs.csv ----------------------------------------------------------------------
    parts, checks = [], []
    for film in C.FILMS:
        motion, mdy, _ = extra(f"motion_{film}_imu_clean88_25Hz.npz")
        for m, label in MARKERS.items():
            raw, _, rdy = official("raw92", m, film)
            clean, _, cdy = official("clean88", m, film)
            assert list(cdy) == list(mdy)
            ix = np.array([list(rdy).index(d) for d in cdy])
            for i, t in enumerate(TRIMS):
                Y, X = raw[i][np.ix_(ix, ix)], motion[i]
                slope = np.polyfit(X.ravel(), Y.ravel(), 1)[0]
                Z = Y - slope * (X - X.mean())
                parts.append(ab_frame(cdy).assign(film=film, chromophore=label, trim_s=t, wtc_unchanged=Y.ravel(),
                                                   wtc_own_motion_regressed=clean[i].ravel(), motion_coherence=X.ravel(),
                                                   coupling_slope=slope, wtc_coupling_adjusted=Z.ravel()))
                sel = lambda b, l=label, f=film, t=t: (b.chromophore == l) & (b.film == f) & (b.trim_s == t)
                checks += [(sel, "wtc_unchanged", Y), (sel, "wtc_own_motion_regressed", clean[i]),
                           (sel, "motion_coherence", X), (sel, "wtc_coupling_adjusted", Z)]
    cols = ["film", "chromophore", "trim_s", "a_dyad", "b_dyad", "kind", "a_group", "b_group", "wtc_unchanged",
            "wtc_own_motion_regressed", "motion_coherence", "coupling_slope", "wtc_coupling_adjusted"]
    write("motion_pairs.csv", pd.concat(parts)[cols], checks)

    # ---- phase_pairs.csv -----------------------------------------------------------------------
    parts, checks = [], []
    for version in ["raw92", "clean88"]:
        for m, label in MARKERS.items():
            for film in C.FILMS:
                M, dyads, feats = extra(f"phase_{film}_{m}_{version}_25Hz.npz")
                f = {k: M[j] for j, k in enumerate(feats)}
                frame = ab_frame(dyads).assign(film=film, chromophore=label, version=version,
                                               mean_phase_deg=np.degrees(np.arctan2(f["resultant_y"], f["resultant_x"])).ravel(),
                                               phase_consistency=np.hypot(f["resultant_x"], f["resultant_y"]).ravel(),
                                               **{k: v.ravel() for k, v in f.items()})
                parts.append(frame)
                checks += [(lambda b, v=version, l=label, fi=film: (b.version == v) & (b.chromophore == l) & (b.film == fi),
                            k, f[k]) for k in feats]
    write("phase_pairs.csv", pd.concat(parts), checks)

    # ---- wtc_channels.csv ----------------------------------------------------------------------
    names = ["S1_D1 S2_D1 S3_D1 S2_D2 S4_D2 S2_D3 S3_D3 S4_D3 S5_D3 S4_D4 S6_D4 S4_D5 S5_D5 S6_D5 S7_D5 "
             "S6_D6 S8_D6 S6_D7 S7_D7 S8_D7 S9_D7 S8_D8 S9_D8 S10_D8"][0].split()
    parts, checks = [], []
    for version in ["raw92", "clean88"]:
        for m, label in MARKERS.items():
            for film in C.FILMS:
                _, _, dyads = official(version, m, film)
                base = ab_frame(dyads)[["a_dyad", "b_dyad", "kind"]]
                for k, ch in enumerate(names):
                    with np.load(N25 / f"channel/{film}_{m}_{version}_ch{k:02d}.npz") as z:
                        W = z["wtc"][0]
                    parts.append(base.assign(film=film, chromophore=label, version=version, channel=ch, wtc=W.ravel()))
                    checks.append((lambda b, v=version, l=label, fi=film, c=ch: (b.version == v) & (b.chromophore == l)
                                   & (b.film == fi) & (b.channel == c), "wtc", W))
    write("wtc_channels.csv", pd.concat(parts)[["film", "chromophore", "version", "channel", "a_dyad", "b_dyad", "kind", "wtc"]], checks)

    # ---- spatial_pairs.csv ---------------------------------------------------------------------
    sp = np.load(SPATIAL / "WTC_official_25Hz/Q2_matrices.npz", allow_pickle=True)
    dyads = sp["dyads"].astype(str)
    parts, checks = [], []
    for key in sorted(k for k in sp.files if k != "dyads"):
        film, m, version, _, summary = key.split("_", 4)
        M = sp[key]
        parts.append(ab_frame(dyads).assign(film=film, chromophore=MARKERS[m], version=version, summary=summary, wtc=M.ravel()))
        checks.append((lambda b, f=film, l=MARKERS[m], v=version, s=summary: (b.film == f) & (b.chromophore == l)
                       & (b.version == v) & (b.summary == s), "wtc", M))
    write("spatial_pairs.csv", pd.concat(parts)[["film", "chromophore", "version", "summary", "a_dyad", "b_dyad", "kind",
                                                 "a_group", "b_group", "wtc"]], checks)

    # ---- block_pairs.csv -----------------------------------------------------------------------
    parts, checks = [], []
    for m, label in MARKERS.items():
        for block in ["Rest1", "Film1", "Talk1", "Film2", "Talk2", "Film3", "Rest2"]:
            M, dyads, _ = extra(f"rest_{block}_{m}_raw92_25Hz.npz")
            parts.append(ab_frame(dyads).assign(block=block, chromophore=label, wtc=M[0].ravel()))
            checks.append((lambda b, k=block, l=label: (b.block == k) & (b.chromophore == l), "wtc", M[0]))
    write("block_pairs.csv", pd.concat(parts)[["block", "chromophore", "a_dyad", "b_dyad", "kind", "a_group", "b_group", "wtc"]], checks)

    # ---- isc_pairs.csv -------------------------------------------------------------------------
    parts, checks = [], []
    q1 = np.load(SPATIAL / "Q1_Spatial_25Hz_matrices.npz")
    for ids, mats, keyfmt, versions, sample in [
            (q1["ids"].astype(str), q1, "{film}_{m}_{v}", ["raw", "gsr", "pc1"], "92 participants"),
            (None, None, "{film}_{v}", ["unchanged", "cleaned"], "44 IMU dyads")]:
        for m, label in MARKERS.items():
            if sample == "44 IMU dyads":
                mats = np.load(C.RESULTS / f"isc_motion_{m}.npz")
                ids = mats["ids"].astype(str)
            iu = np.triu_indices(len(ids), 1)
            for film in C.FILMS:
                for v in versions:
                    M = mats[keyfmt.format(film=film, m=m, v=v)]
                    if M.ndim == 3:                                    # channels x people x people -> channel mean
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN partner cells
                            M = np.nanmean(M, axis=0)
                    ok = ~np.isnan(M[iu])
                    a, b = ids[iu[0]][ok], ids[iu[1]][ok]
                    parts.append(pd.DataFrame(dict(sample=sample, film=film, chromophore=label, version=v, a_id=a, b_id=b,
                                                   isc=M[iu][ok])))
                    checks.append((lambda d, s=sample, f=film, l=label, vv=v: (d["sample"] == s) & (d.film == f)
                                   & (d.chromophore == l) & (d.version == vv), "isc", M[iu][ok]))
    write("isc_pairs.csv", pd.concat(parts), checks)
