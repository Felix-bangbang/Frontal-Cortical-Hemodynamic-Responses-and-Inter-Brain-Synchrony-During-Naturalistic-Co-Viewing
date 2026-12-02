"""Every table of the manuscript (Tables 1-5) and supplement (Tables S1-S23) as a CSV in the paper's row order,
with each printed number as an unrounded column, read from the repository outputs (no statistics computed here).

Writes tables/<name>.csv, tables/text_values.csv (numbers quoted in the running text, with their source) and
tables/sources.csv (the output files each table is read from).

    python make_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "analysis" / "results"
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
rd = pd.read_csv
Q1 = rd(R / "q1_isc.csv")
MI = rd(R / "motion_isc.csv")
Q2O = rd(R / "native25/official_results/Q2_Official_PyWavelets25Hz.csv")
DIR = rd(R / "native25/official_results/Direct_Stimulus_Contrasts25Hz.csv")
SENS = rd(R / "spatial25/WTC_official_25Hz/Q2_Sensitivity_CI.csv")
U = R / "statistics/updated_results"
B5 = R / "statistics/batch05"
MC, LAT, Q3F = rd(U / "Monte_Carlo_1million_Precision_Check.csv"), rd(U / "Q2_Latin_Matched_25Hz.csv"), rd(U / "Q3_Familiarity_All_Motion_Trim_25Hz.csv")
UN44, CPL, RAY = rd(U / "Q2_Unadjusted44_25Hz.csv"), rd(U / "Motion_Coupling_Adjusted_25Hz.csv"), rd(U / "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv")
WF, INT, RTS = rd(U / "Q2_Within_Familiarity_25Hz.csv"), rd(U / "Q2_Familiarity_Interaction_25Hz.csv"), rd(U / "Rest_Talk_Slots_25Hz.csv")
FVR, SHIFT = rd(U / "Film250_vs_Rest_25Hz.csv"), rd(U / "Film250_Session_Shift_25Hz.csv")
QG, EU, TOST = rd(B5 / "Quality_Group_Comparisons.csv"), rd(B5 / "Effect_Uncertainty.csv"), rd(B5 / "TOST_Margin_Sensitivity.csv")
BF, POW = rd(B5 / "Bayes_Factor_Sensitivity.csv"), rd(B5 / "Power_Sensitivity.csv")

FILMS = ["Audio", "Comedy", "Horror"]
SHOW = {"Audio": "Audio", "Comedy": "Comic", "Horror": "Horror", "all films": "All conditions"}
TRIMS = [0, 30, 60, 120]
sources = []


def one(frame, **sel):
    """The single row of frame matching every column == value in sel."""
    m = np.ones(len(frame), bool)
    for k, v in sel.items():
        m &= (frame[k] == v).to_numpy()
    assert m.sum() == 1, (sel, m.sum())
    return frame[m].iloc[0]


def table(name, caption, rows, cells, source):
    """rows: list of dicts (labels + numbers) in printed order; cells: the printed columns, each a label or the numbers it shows."""
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")
    sources.append(dict(table=name, caption=caption.rstrip('.'), source=source,
                        printed_columns=' | '.join(c if isinstance(c, str) else ' '.join(c) for c in cells)))


def mc(family, marker, condition, null=None):
    sel = dict(family=family, marker=marker, condition=condition)
    return one(MC if null is None else MC[MC.null == null], **sel)


# ---- Table 1, S1, S9: pseudo-dyad ISC --------------------------------------------------------------------
rows = []
for f in FILMS + ["all films"]:
    r = one(Q1, chromophore="hbo", version="raw", film=f)
    rows.append(dict(stimulus=SHOW[f], mean_z=r.mean_isc, ci_low=r.ci_low, ci_high=r.ci_high, median_z=r.median_isc,
                     n_positive=r.n_positive, rank_biserial=r.rank_biserial, wilcoxon_q=r.q_fdr_3))
table("Table_1", "Table 1.", rows, ["stimulus", ["mean_z", "ci_low", "ci_high"], ["median_z"], ["n_positive"], ["rank_biserial"], ["wilcoxon_q"]],
      "analysis/results/q1_isc.csv (raw)")
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        row = dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], stimulus=SHOW[f])
        for v in ["raw", "gsr", "pc1"]:
            r = one(Q1, chromophore=m, version=v, film=f)
            row.update({f"{v}_z": r.mean_isc, f"{v}_ci_low": r.ci_low, f"{v}_ci_high": r.ci_high, f"{v}_q3": r.q_fdr_3})
        rows.append(row)
table("Table_S1", "Table S1.", rows, ["measure", "stimulus"] + [[f"{v}_z", f"{v}_ci_low", f"{v}_ci_high", f"{v}_q3"] for v in ["raw", "gsr", "pc1"]],
      "analysis/results/q1_isc.csv")
rows = []
for f in FILMS:
    r = one(Q1, chromophore="hbr", version="raw", film=f)
    rows.append(dict(stimulus=SHOW[f], mean_z=r.mean_isc, ci_low=r.ci_low, ci_high=r.ci_high, n_positive=r.n_positive, n=r.n,
                     wilcoxon_q=r.q_fdr_3, signflip_p=r.p_signflip))
table("Table_S9", "Table S9.", rows, ["stimulus", ["mean_z", "ci_low", "ci_high"], ["n_positive", "n"], ["wilcoxon_q"], ["signflip_p"]],
      "analysis/results/q1_isc.csv (HbR raw)")

# ---- Table 2, S10: real vs pseudo, 0 s -----------------------------------------------------------------------
rows = []
for f in FILMS + ["all films"]:
    r = one(Q2O, version="raw92", marker="hbo", trim_s=0, film=f)
    row = dict(stimulus=SHOW[f], real=r.real, pseudo=r.pseudo, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high)
    if f != "all films":
        p = mc("rawQ2", "hbo", f)
        row.update(p_one_sided=p.p_one_greater, p_two_sided=p.p_two, q3=p.q_fdr3)
    rows.append(row)
table("Table_2", "Table 2.", rows, ["stimulus", ["real"], ["pseudo"], ["delta", "ci_low", "ci_high"], ["p_one_sided"], ["p_two_sided"], ["q3"]],
      "Q2_Official_PyWavelets25Hz.csv (raw92, 0 s); p and q: Monte_Carlo_1million_Precision_Check.csv (rawQ2)")
rows = []
for f in FILMS:
    r, p = one(Q2O, version="raw92", marker="hbr", trim_s=0, film=f), mc("rawQ2", "hbr", f)
    rows.append(dict(stimulus=SHOW[f], real=r.real, pseudo=r.pseudo, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high,
                     p_two_sided=p.p_two, q3=p.q_fdr3, q6=p.q_fdr6, p_one_sided=p.p_one_greater))
table("Table_S10", "Table S10.", rows, ["stimulus", ["real"], ["pseudo"], ["delta", "ci_low", "ci_high"], ["p_two_sided"], ["q3"], ["q6"]],
      "Q2_Official_PyWavelets25Hz.csv (raw92 HbR, 0 s); p, q: Monte_Carlo_1million_Precision_Check.csv")


def q2_row(m, f, t):
    """real vs pseudo at one trim: 0 s with the one-million p and q, otherwise the 100,000 re-matching values."""
    r = one(Q2O, version="raw92", marker=m, trim_s=t, film=f)
    if t == 0:
        p = mc("rawQ2", m, f)
        return r, p.p_two, p.q_fdr3, p.q_fdr6
    return r, r.p_two, r.p_FDR_3films, r.p_FDR_6markers_films


# ---- Table 3, S2: trims -------------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        row = dict(stimulus=SHOW[f] + ("" if m == "hbo" else " (HbR)"))
        for t in TRIMS:
            r, _, q3, _ = q2_row(m, f, t)
            row.update({f"delta_{t}s": r.delta, f"q3_{t}s": q3})
        rows.append(row)
table("Table_3", "Table 3.", rows, ["stimulus"] + [[f"delta_{t}s", f"q3_{t}s"] for t in TRIMS],
      "Q2_Official_PyWavelets25Hz.csv (raw92); 0 s q: Monte_Carlo_1million_Precision_Check.csv")
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        for t in TRIMS:
            r, p, q3, q6 = q2_row(m, f, t)
            rows.append(dict(stimulus=SHOW[f] + ("" if m == "hbo" else " (HbR)"), trim_s=t, real=r.real, pseudo=r.pseudo,
                             delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high, p_two_sided=p, q3=q3, q6=q6))
table("Table_S2", "Table S2.", rows, ["stimulus", "trim_s", ["real"], ["pseudo"], ["delta", "ci_low", "ci_high"], ["p_two_sided"], ["q3", "q6"]],
      "Q2_Official_PyWavelets25Hz.csv (raw92); 0 s p, q: Monte_Carlo_1million_Precision_Check.csv")

# ---- Table 4, S5, S8, S13: friends vs strangers ---------------------------------------------------------
rows = []
for f in FILMS + ["all films"]:
    r = one(Q3F, marker="hbo", version="raw92", trim_s=0, film=f)
    rows.append(dict(stimulus=SHOW[f], friends_mean=r.friend_mean, friends_median=r.friend_median, strangers_mean=r.stranger_mean,
                     strangers_median=r.stranger_median, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high, rank_biserial=r.rank_biserial,
                     p=r.p_two, q3=r.q_fdr, ci_low_bonferroni_98_33=r.ci_low_bonf3, ci_high_bonferroni_98_33=r.ci_high_bonf3))
table("Table_4", "Table 4.", rows, ["stimulus", ["friends_mean", "friends_median"], ["strangers_mean", "strangers_median"],
                                    ["delta", "ci_low", "ci_high"], ["rank_biserial"], ["p"], ["q3"]],
      "Q3_Familiarity_All_Motion_Trim_25Hz.csv (HbO raw92, 0 s)")
rows = []
for f in FILMS:
    for t in TRIMS:
        r = one(Q3F, marker="hbo", version="raw92", trim_s=t, film=f)
        rows.append(dict(stimulus=SHOW[f], trim_s=t, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p_two, q3=r.q_fdr))
table("Table_S5", "Table S5.", rows, ["stimulus", "trim_s", ["delta", "ci_low", "ci_high"], ["p"], ["q3"]],
      "Q3_Familiarity_All_Motion_Trim_25Hz.csv (HbO raw92)")
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        row = dict(stimulus=SHOW[f] + ("" if m == "hbo" else " (HbR)"))
        for v in ["raw44", "own_motion44", "coupling44"]:
            r = one(Q3F, marker=m, version=v, trim_s=0, film=f)
            row.update({f"{v}_delta": r.delta, f"{v}_q3": r.q_fdr, f"{v}_ci_low": r.ci_low, f"{v}_ci_high": r.ci_high})
        rows.append(row)
table("Table_S8", "Table S8.", rows, ["stimulus"] + [[f"{v}_delta", f"{v}_q3", f"{v}_ci_low", f"{v}_ci_high"] for v in ["raw44", "own_motion44", "coupling44"]],
      "Q3_Familiarity_All_Motion_Trim_25Hz.csv (raw44, own_motion44, coupling44; 0 s)")
rows = []
for f in FILMS:
    r = one(Q3F, marker="hbr", version="raw92", trim_s=0, film=f)
    rows.append(dict(stimulus=SHOW[f], friends_mean=r.friend_mean, strangers_mean=r.stranger_mean, delta=r.delta, ci_low=r.ci_low,
                     ci_high=r.ci_high, p=r.p_two, q3=r.q_fdr))
table("Table_S13", "Table S13.", rows, ["stimulus", ["friends_mean"], ["strangers_mean"], ["delta", "ci_low", "ci_high"], ["p"], ["q3"]],
      "Q3_Familiarity_All_Motion_Trim_25Hz.csv (HbR raw92, 0 s)")

# ---- Table 5, S14, S15: phase -----------------------------------------------------------------------------
PH = ["angle_deg", "angle_ci_low", "angle_ci_high"], ["Rbar", "R_ci_low", "R_ci_high"]
for name, cap, m in [("Table_5", "Table 5.", "hbo"), ("Table_S14", "Table S14.", "hbr")]:
    rows = []
    for f in FILMS:
        r = one(RAY, version="raw92", marker=m, film=f)
        rows.append(dict(stimulus=SHOW[f], **{k: r[k] for k in PH[0] + PH[1]}, rayleigh_q3=r.rayleigh_p_q3, vtest_q3=r.vtest_p_q3))
    table(name, cap, rows, ["stimulus", PH[0], PH[1], ["rayleigh_q3"], ["vtest_q3"]], f"Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv ({m} raw92)")
rows = []
for v, label in [("raw92", "Unadjusted"), ("clean88", "Own motion")]:
    for m in ["hbo", "hbr"]:
        for f in FILMS:
            r = one(RAY, version=v, marker=m, film=f)
            rows.append(dict(specification=label + {"hbo": "HbO", "hbr": "HbR"}[m], stimulus=SHOW[f], **{k: r[k] for k in PH[0] + PH[1]},
                             pseudo_mean_Rbar=r.matched_pseudo_R_mean, rayleigh_q3=r.rayleigh_p_q3, vtest_q3=r.vtest_p_q3,
                             Rbar_vs_pseudo_q3=r.R_p_two_q3, cosine_vs_pseudo_q3=r.cos_p_two_q3))
table("Table_S15", "Table S15.", rows, ["specification", "stimulus", PH[0], PH[1], ["pseudo_mean_Rbar"], ["rayleigh_q3", "vtest_q3"],
                                        ["Rbar_vs_pseudo_q3", "cosine_vs_pseudo_q3"]], "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv")

# ---- S3: order-matched null ----------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for typ, lab, show in [("Q2", f, SHOW[f]) for f in FILMS] + [("contrast", c, c.replace("Comedy", "Comic").replace("-", " – "))
                                                                  for c in ["Comedy-Audio", "Comedy-Horror", "Horror-Audio"]]:
        r = one(LAT, marker=m, type=typ, label=lab)
        rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], condition=show, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high,
                         p_two_sided=r.p_two, q3=r.q_fdr, q6=r.q_joint))
table("Table_S3", "Table S3.", rows, ["measure", "condition", ["delta", "ci_low", "ci_high"], ["p_two_sided"], ["q3"], ["q6"]],
      "Q2_Latin_Matched_25Hz.csv")

# ---- S4: spatial, frequency and window checks ---------------------------------------------------------------
rows = []
for v, s, lab in [("raw", "full_50s", "Raw 50 s"), ("gsr", "full_50s", "GSR"), ("pc1", "full_50s", "PC1 removed"),
                  ("sub08", "full_50s", "Refiltered .02–.08 Hz"), ("raw", "full_100s", "Raw 100 s"), ("raw", "full_150s", "Raw 150 s"),
                  ("raw", "full_block", "Raw whole block")]:
    for f in FILMS:
        row = dict(specification=lab, stimulus=SHOW[f])
        for m in ["hbo", "hbr"]:
            r = one(SENS, version=v, summary=s, marker=m, film=f)
            row.update({f"{m}_delta": r.delta, f"{m}_ci_low": r.ci_low, f"{m}_ci_high": r.ci_high, f"{m}_q3": r.q_fdr_3,
                        f"{m}_q6": r.q_fdr_6, f"{m}_q42": r.q_fdr_42})
        rows.append(row)
table("Table_S4", "Table S4.", rows, ["specification", "stimulus"] + [[f"{m}_delta", f"{m}_ci_low", f"{m}_ci_high", f"{m}_q3", f"{m}_q6", f"{m}_q42"]
                                                                       for m in ["hbo", "hbr"]], "Q2_Sensitivity_CI.csv")

# ---- S6, S12: motion-regressed ISC ---------------------------------------------------------------------------
for name, cap, ch in [("Table_S6", "Table S6.", "HbO"), ("Table_S12", "Table S12.", "HbR")]:
    rows = []
    for f in FILMS:
        row = dict(measure=ch, stimulus=SHOW[f])
        for v, k in [("unchanged", "unadjusted"), ("own motion regressed out", "regressed")]:
            r = one(MI, chromophore=ch, version=v, film=f)
            row.update({f"{k}_z": r.isc, f"{k}_ci_low": r.ci_low, f"{k}_ci_high": r.ci_high, f"{k}_q3": r.p_fdr})
        rows.append(row)
    table(name, cap, rows, ["measure", "stimulus"] + [[f"{k}_z", f"{k}_ci_low", f"{k}_ci_high", f"{k}_q3"] for k in ["unadjusted", "regressed"]],
          f"analysis/results/motion_isc.csv ({ch})")

# ---- S7, S11: joint boundary and motion -------------------------------------------------------------------
for name, cap, m in [("Table_S7", "Table S7.", "hbo"), ("Table_S11", "Table S11.", "hbr")]:
    rows = []
    for t in TRIMS:
        for f in FILMS:
            u, o, c = one(UN44, marker=m, film=f, trim_s=t), one(Q2O, version="clean88", marker=m, film=f, trim_s=t), one(CPL, marker=m, film=f, trim_s=t)
            oq3, oq6 = (o.p_FDR_3films, o.p_FDR_6markers_films) if t != 60 else tuple(mc("clean60", m, f)[["q_fdr3", "q_fdr6"]])
            rows.append(dict(stimulus_trim=SHOW[f] + ("" if t == 0 else f" / {t} s"),
                             unchanged_delta=u.delta, unchanged_ci_low=u.ci_low, unchanged_ci_high=u.ci_high, unchanged_q3=u.q_fdr, unchanged_q6=u.q_joint,
                             own_motion_delta=o.delta, own_motion_ci_low=o.ci_low, own_motion_ci_high=o.ci_high, own_motion_q3=oq3, own_motion_q6=oq6,
                             coupling_delta=c.delta, coupling_ci_low=c.ci_low, coupling_ci_high=c.ci_high, coupling_q3=c.q_fdr, coupling_q6=c.q_joint))
    table(name, cap, rows, ["stimulus_trim"] + [[f"{k}_delta", f"{k}_ci_low", f"{k}_ci_high", f"{k}_q3", f"{k}_q6"] for k in ["unchanged", "own_motion", "coupling"]],
          f"Q2_Unadjusted44_25Hz.csv; Q2_Official_PyWavelets25Hz.csv (clean88; 60 s q: Monte_Carlo clean60); Motion_Coupling_Adjusted_25Hz.csv ({m})")

# ---- S16: signal quality -------------------------------------------------------------------------------------------
rows = [dict(measure=lab, friends=r.friend_mean, strangers=r.stranger_mean, difference=r.difference, ci_low=r.ci95_low, ci_high=r.ci95_high, q3=r.p_fdr3)
        for lab, r in zip(["Mean retained channels / participant", "Participant median SCI (group mean)", "Mean shared valid channels / real dyad"],
                          [one(QG, measure=k) for k in ["mean_retained", "mean_sci_median", "matched_channels"]])]
table("Table_S16", "Table S16.", rows, ["measure", ["friends"], ["strangers"], ["difference", "ci_low", "ci_high"], ["q3"]], "Quality_Group_Comparisons.csv")

# ---- S17: direct contrasts ---------------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for c in ["Comedy-Audio", "Comedy-Horror", "Horror-Audio"]:
        r, p = one(DIR, version="raw92", marker=m, trim_s=0, comparison=c), mc("raw_direct", m, c)
        rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], contrast=c.replace("Comedy", "Comic").replace("-", " – "), delta=r.delta,
                         ci_low=r.ci_low, ci_high=r.ci_high, p_two_sided=p.p_two, q3=p.q_fdr3, q6=p.q_fdr6))
table("Table_S17", "Table S17.", rows, ["measure", "contrast", ["delta", "ci_low", "ci_high"], ["p_two_sided"], ["q3"], ["q6"]],
      "Direct_Stimulus_Contrasts25Hz.csv (raw92, 0 s); p, q: Monte_Carlo_1million_Precision_Check.csv (raw_direct)")

# ---- S18: within familiarity groups -------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        fr, st, it = one(WF, marker=m, film=f, group="friend"), one(WF, marker=m, film=f, group="stranger"), one(INT, marker=m, film=f)
        rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], stimulus=SHOW[f],
                         friends_delta=fr.delta, friends_ci_low=fr.ci_low, friends_ci_high=fr.ci_high, friends_q3=fr.q_fdr,
                         strangers_delta=st.delta, strangers_ci_low=st.ci_low, strangers_ci_high=st.ci_high, strangers_q3=st.q_fdr,
                         difference=it.delta, difference_ci_low=it.ci_low, difference_ci_high=it.ci_high, difference_q3=it.q_fdr))
table("Table_S18", "Table S18.", rows, ["measure", "stimulus", ["friends_delta", "friends_ci_low", "friends_ci_high", "friends_q3"],
                                         ["strangers_delta", "strangers_ci_low", "strangers_ci_high", "strangers_q3"],
                                         ["difference", "difference_ci_low", "difference_ci_high", "difference_q3"]],
      "Q2_Within_Familiarity_25Hz.csv; Q2_Familiarity_Interaction_25Hz.csv")

# ---- S19: 250-s blocks -----------------------------------------------------------------------------------------------
order = [("Rest1", "unrestricted"), ("Rest1", "order_matched"), ("Film1", "order_matched"), ("Talk1", "unrestricted"), ("Talk1", "order_matched"),
         ("Film2", "order_matched"), ("Talk2", "unrestricted"), ("Talk2", "order_matched"), ("Film3", "order_matched"),
         ("Rest2", "unrestricted"), ("Rest2", "order_matched")]
BLOCK = {"Rest1": "Rest 1", "Film1": "Viewing 1", "Talk1": "Talk 1", "Film2": "Viewing 2", "Talk2": "Talk 2", "Film3": "Viewing 3", "Rest2": "Rest 2"}
rows = []
for m in ["hbo", "hbr"]:
    for b, n in order:
        r = one(RTS, marker=m, block=b, null=n)
        rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], block=BLOCK[b], null={"unrestricted": "Unrestricted", "order_matched": "Order-matched"}[n],
                         real=r.real, pseudo=r.pseudo, delta=r.delta, ci_low=r.ci_low, ci_high=r.ci_high, q=r.q_fdr))
table("Table_S19", "Table S19.", rows, ["measure", "block", "null", ["real"], ["pseudo"], ["delta", "ci_low", "ci_high"], ["q"]], "Rest_Talk_Slots_25Hz.csv")

# ---- S20: stimulus minus rest ----------------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for f in FILMS:
        for b in ["Rest1", "Rest2"]:
            r, p = one(FVR, marker=m, film=f, baseline=b), mc(f"film250_minus_{b}", m, f)
            rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], stimulus=SHOW[f], reference=BLOCK[b], delta=r.delta, ci_low=r.ci_low,
                             ci_high=r.ci_high, p_two_sided=p.p_two, q3=p.q_fdr3, q6=p.q_fdr6))
table("Table_S20", "Table S20.", rows, ["measure", "stimulus", "reference", ["delta", "ci_low", "ci_high"], ["p_two_sided"], ["q3"], ["q6"]],
      "Film250_vs_Rest_25Hz.csv; p, q: Monte_Carlo_1million_Precision_Check.csv (matched46)")

# ---- S21, S22: equivalence, Bayes factors and power ------------------------------------------------------------------
rows21, rows22 = [], []
for q in ["Q2", "Q3"]:
    for mk in ["HbO", "HbR"]:
        for f in FILMS:
            base = dict(question=q, marker=mk, condition=f, specification="full")
            e = one(EU, **base)
            row = dict(question=q, measure=mk, stimulus=SHOW[f], ci90_t_low=e.ci90_t_low, ci90_t_high=e.ci90_t_high)
            for mg in [.0025, .005, .01, .02]:
                row[f"tost_p_bonf6_{mg:g}"] = one(TOST, **base, margin=mg).p_bonf6
            rows21.append(row)
            if q == "Q2":
                model, scale = "Student-t summary likelihood, normal raw-effect prior", .01
            else:
                model, scale = "JZS independent groups, equal variance", np.sqrt(.5)
            bf = BF[(BF.question == q) & (BF.marker == mk) & (BF.condition == f) & (BF.specification == "full") & (BF.model == model)]
            default = bf.loc[np.isclose(bf.prior_scale, scale), "BF10"]
            assert len(default) == 1
            row = dict(question=q, measure=mk, stimulus=SHOW[f], bf10_default=default.iloc[0], bf10_min=bf.BF10.min(), bf10_max=bf.BF10.max())
            pw = POW[(POW.question == q) & (POW.marker == mk) & (POW.condition == f) & (POW.specification == "full") & (POW.family == "Bonferroni3") & (POW.power == .8)]
            row["mde_t"] = one(pw, method="t approximation using design-scale SE; fixed variance").MDE
            if q == "Q2":
                sh = BF[(BF.question == q) & (BF.marker == mk) & (BF.condition == f) & (BF.specification == "full")
                        & (BF.model == "Conditional fixed-matrix Gaussian shift, normal raw-effect prior") & np.isclose(BF.prior_scale, .01)]
                row["bf10_shift"] = one(sh).BF10
                row["mde_rematch"] = one(pw, method="conditional fixed-matrix rematching location shift").MDE
            rows22.append(row)
table("Table_S21", "Table S21.", rows21, ["question", "measure", "stimulus", ["ci90_t_low", "ci90_t_high"]] + [[f"tost_p_bonf6_{mg:g}"] for mg in [.0025, .005, .01, .02]],
      "Effect_Uncertainty.csv (90% t CI); TOST_Margin_Sensitivity.csv (p_bonf6)")
table("Table_S22", "Table S22.", rows22, ["question", "measure", "stimulus", ["bf10_default"], ["bf10_min", "bf10_max"], ["bf10_shift"], ["mde_t"], ["mde_rematch"]],
      "Bayes_Factor_Sensitivity.csv; Power_Sensitivity.csv (Bonferroni3, 80% power)")

# ---- S23: viewing positions ----------------------------------------------------------------------------------------
rows = []
for m in ["hbo", "hbr"]:
    for c, lab in [("Film2-Film1", "Viewing 2 − Viewing 1"), ("Film3-Film1", "Viewing 3 − Viewing 1"), ("Film3-Film2", "Viewing 3 − Viewing 2")]:
        r = one(SHIFT, marker=m, comparison=c)
        rows.append(dict(measure={"hbo": "HbO", "hbr": "HbR"}[m], contrast=lab, real_change=r.real, real_ci_low=r.real_ci_low,
                         real_ci_high=r.real_ci_high, real_q3=r.real_q_fdr, real_minus_pseudo_change=r.delta, rmp_ci_low=r.ci_low,
                         rmp_ci_high=r.ci_high, rmp_q3=r.q_fdr, friends_minus_strangers=r.group_delta, fms_ci_low=r.group_ci_low,
                         fms_ci_high=r.group_ci_high, fms_q3=r.group_q_fdr))
table("Table_S23", "Table S23.", rows, ["measure", "contrast", ["real_change", "real_ci_low", "real_ci_high", "real_q3"],
                                         ["real_minus_pseudo_change", "rmp_ci_low", "rmp_ci_high", "rmp_q3"],
                                         ["friends_minus_strangers", "fms_ci_low", "fms_ci_high", "fms_q3"]], "Film250_Session_Shift_25Hz.csv")

# ---- numbers in the running text -------------------------------------------------------------------------------
QS = rd(B5 / "Quality_Summary.csv")
QP = rd(B5 / "Quality_Participant_Level.csv")
VAR = rd(R / "spatial25/Spatial_Variance_Removed_25Hz.csv")
q1 = lambda m, f, k="mean_isc": one(Q1, chromophore=m, version="raw", film=f)[k]
q2 = lambda m, f: one(Q2O, version="raw92", marker=m, trim_s=0, film=f)
q3f = lambda m, v, t, f: one(Q3F, marker=m, version=v, trim_s=t, film=f)
ray = lambda v, m, f, k: one(RAY, version=v, marker=m, film=f)[k]
qs = lambda g, meas: one(QS, group=g, measure=meas)["mean"]
pw = POW[(POW.question == "Q3") & (POW.specification == "full") & (POW.power == .8) & POW.method.str.startswith("t approximation")]
bfd = lambda mk: one(BF[np.isclose(BF.prior_scale, .01)], question="Q2", marker=mk, condition="Comedy", specification="full",
                     model="Student-t summary likelihood, normal raw-effect prior").BF10
pct = lambda m, v, fn: 100 * fn(VAR[(VAR.marker == m) & (VAR.version == v)].mean_fraction_removed)
TEXT = [
 ("manuscript", "Mean retained channels were 23.73 per participant and 23.46 shared per real dyad",
  [qs("all", "participant retained channels"), qs("all", "real dyad shared channels")], "Quality_Summary.csv"),
 ("manuscript", "Pseudo-dyad ISC was positive in audio (mean Fisher z = .013), comic (.031), and horror (.044",
  [q1("hbo", f) for f in FILMS], "analysis/results/q1_isc.csv"),
 ("manuscript", "adjusted p ≤ 1.03 × 10⁻¹¹), as did the sign-flip test (p ≤ .0001)",
  [max(q1("hbo", f, "q_fdr_3") for f in FILMS), max(q1("hbo", f, "p_signflip") for f in FILMS)], "analysis/results/q1_isc.csv"),
 ("manuscript", "Sign-flip p = .0001 for each condition", [max(q1("hbo", f, "p_signflip") for f in FILMS)], "analysis/results/q1_isc.csv"),
 ("manuscript", "mean Fisher z = .0054, .0105, and .0214", [q1("hbr", f) for f in FILMS], "analysis/results/q1_isc.csv"),
 ("manuscript", "(real = .7082, pseudo = .7021, difference = +.0062, 95% CI [.0019, .0103]) was significant under the original directional test (adjusted p = .0372), but did not survive two-sided FDR correction (adjusted p = .0744). Neither audio (adjusted p = .4943) nor horror (adjusted p = .1633)",
  [q2("hbo", "Comedy").real, q2("hbo", "Comedy").pseudo, q2("hbo", "Comedy").delta, 95, q2("hbo", "Comedy").ci_low, q2("hbo", "Comedy").ci_high,
   mc("rawQ2", "hbo", "Comedy").q_fdr3_one_greater, mc("rawQ2", "hbo", "Comedy").q_fdr3, mc("rawQ2", "hbo", "Audio").q_fdr3, mc("rawQ2", "hbo", "Horror").q_fdr3],
  "Q2_Official_PyWavelets25Hz.csv; Monte_Carlo_1million_Precision_Check.csv"),
 ("manuscript", "(difference = +.00875, 95% CI [.00541, .01220]; two-sided FDR-adjusted p = .000072; six-test HbO/HbR adjusted p = .000144)",
  [q2("hbr", "Comedy").delta, 95, q2("hbr", "Comedy").ci_low, q2("hbr", "Comedy").ci_high, mc("rawQ2", "hbr", "Comedy").q_fdr3, mc("rawQ2", "hbr", "Comedy").q_fdr6],
  "Q2_Official_PyWavelets25Hz.csv; Monte_Carlo_1million_Precision_Check.csv"),
 ("manuscript", "advantage (+.00785, adjusted p = .01335), but not horror (adjusted p = .05087)",
  [one(DIR, version="raw92", marker="hbr", trim_s=0, comparison="Comedy-Audio").delta, mc("raw_direct", "hbr", "Comedy-Audio").q_fdr3,
   mc("raw_direct", "hbr", "Comedy-Horror").q_fdr3], "Direct_Stimulus_Contrasts25Hz.csv; Monte_Carlo_1million_Precision_Check.csv"),
 ("manuscript", "HbO (difference = +.01136, adjusted p = .0109) and HbR (+.01266, adjusted p = .000060)",
  [one(WF, marker="hbo", film="Comedy", group="friend").delta, one(WF, marker="hbo", film="Comedy", group="friend").q_fdr,
   one(WF, marker="hbr", film="Comedy", group="friend").delta, one(WF, marker="hbr", film="Comedy", group="friend").q_fdr], "Q2_Within_Familiarity_25Hz.csv"),
 ("manuscript", "(adjusted p = .1195 and .1279, respectively", [one(INT, marker="hbo", film="Comedy").q_fdr, one(INT, marker="hbr", film="Comedy").q_fdr],
  "Q2_Familiarity_Interaction_25Hz.csv"),
 ("manuscript", "exceeded initial rest (+.01153, adjusted p = .0255) and final rest (+.01654, adjusted p = .000060); the initial-rest comparison was sensitive to six-test correction (p = .0509)",
  [one(FVR, marker="hbr", film="Comedy", baseline="Rest1").delta, mc("film250_minus_Rest1", "hbr", "Comedy").q_fdr3,
   one(FVR, marker="hbr", film="Comedy", baseline="Rest2").delta, mc("film250_minus_Rest2", "hbr", "Comedy").q_fdr3,
   mc("film250_minus_Rest1", "hbr", "Comedy").q_fdr6], "Film250_vs_Rest_25Hz.csv; Monte_Carlo_1million_Precision_Check.csv"),
 ("manuscript", "(default BF₁₀ = 7.57 and 3,220", [bfd("HbO"), bfd("HbR")], "Bayes_Factor_Sensitivity.csv (Student-t, SD .010)"),
 ("manuscript", "yielded differences of +.00579 (adjusted p = .1382) for HbO and +.00569 (95% CI [.00162, .01004], adjusted p = .0260) for HbR. The HbR contrast did not survive six-test correction (p = .0519)",
  [one(Q2O, version="clean88", marker="hbo", trim_s=60, film="Comedy").delta, mc("clean60", "hbo", "Comedy").q_fdr3,
   one(Q2O, version="clean88", marker="hbr", trim_s=60, film="Comedy").delta, 95, one(Q2O, version="clean88", marker="hbr", trim_s=60, film="Comedy").ci_low,
   one(Q2O, version="clean88", marker="hbr", trim_s=60, film="Comedy").ci_high, mc("clean60", "hbr", "Comedy").q_fdr3, mc("clean60", "hbr", "Comedy").q_fdr6],
  "Q2_Official_PyWavelets25Hz.csv (clean88, 60 s); Monte_Carlo_1million_Precision_Check.csv (clean60)"),
 ("manuscript", "(+.00869; three-/six-test adjusted p = .00030/.00060",
  [one(CPL, marker="hbr", film="Comedy", trim_s=60).delta, one(CPL, marker="hbr", film="Comedy", trim_s=60).q_fdr, one(CPL, marker="hbr", film="Comedy", trim_s=60).q_joint],
  "Motion_Coupling_Adjusted_25Hz.csv"),
 ("manuscript", "(difference = +.0094, unadjusted 95% CI [.0006, .0185], uncorrected p = .019), but the FDR-adjusted value was .056. Horror showed a small difference in the opposite direction (−.0034; adjusted p = .742)",
  [q3f("hbo", "raw92", 0, "Comedy").delta, 95, q3f("hbo", "raw92", 0, "Comedy").ci_low, q3f("hbo", "raw92", 0, "Comedy").ci_high, q3f("hbo", "raw92", 0, "Comedy").p_two,
   q3f("hbo", "raw92", 0, "Comedy").q_fdr, q3f("hbo", "raw92", 0, "Horror").delta, q3f("hbo", "raw92", 0, "Horror").q_fdr], "Q3_Familiarity_All_Motion_Trim_25Hz.csv"),
 ("manuscript", "for the comic mean difference [−.00144, .02019]", [q3f("hbo", "raw92", 0, "Comedy").ci_low_bonf3, q3f("hbo", "raw92", 0, "Comedy").ci_high_bonf3],
  "Q3_Familiarity_All_Motion_Trim_25Hz.csv (98.33% Bonferroni)"),
 ("manuscript", "from .00938 to .00688; it was no longer nominally significant (uncorrected p = .292",
  [q3f("hbo", "raw92", 0, "Comedy").delta, q3f("hbo", "raw92", 60, "Comedy").delta, q3f("hbo", "raw92", 60, "Comedy").p_two], "Q3_Familiarity_All_Motion_Trim_25Hz.csv"),
 ("manuscript", "(all three-stimulus FDR-adjusted p ≥ .272)", [min(q3f("hbr", "raw92", 0, f).q_fdr for f in FILMS)], "Q3_Familiarity_All_Motion_Trim_25Hz.csv"),
 ("manuscript", "for d = .85 (alpha = .05) or .99", [pw[pw.family == "single"].standardized_MDE.max(), .05, pw[pw.family == "Bonferroni3"].standardized_MDE.max()],
  "Power_Sensitivity.csv (largest over the six comparisons)"),
 ("manuscript", "favored friends in comic (+.01056) and strangers in horror (−.01139); both adjusted p = .05047",
  [q3f("hbo", "own_motion44", 0, "Comedy").delta, q3f("hbo", "own_motion44", 0, "Horror").delta, q3f("hbo", "own_motion44", 0, "Comedy").q_fdr],
  "Q3_Familiarity_All_Motion_Trim_25Hz.csv (own_motion44)"),
 ("manuscript", "(+.00829 and +.00545), but HbR changed in opposite directions (+.00359 and −.00402)",
  [one(SHIFT, marker=m, comparison=c).real for m in ["hbo", "hbr"] for c in ["Film2-Film1", "Film3-Film2"]], "Film250_Session_Shift_25Hz.csv"),
 ("manuscript", "(Rayleigh FDR-adjusted p = .0006 and .00012, respectively), but not audio (p = .241",
  [ray("raw92", "hbo", f, "rayleigh_p_q3") for f in ["Comedy", "Horror", "Audio"]], "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv"),
 ("manuscript", "the comic V-test favored zero phase (FDR-adjusted p = .009), whereas Rayleigh nonuniformity did not survive correction (p = .056)",
  [ray("raw92", "hbr", "Comedy", "vtest_p_q3"), ray("raw92", "hbr", "Comedy", "rayleigh_p_q3")], "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv"),
 ("manuscript", "remained non-uniform (both adjusted p = .00126", [ray("clean88", "hbo", "Comedy", "rayleigh_p_q3")], "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv (clean88)"),
 ("supplement", "GSR removed approximately 47–52% of HbO and 36–38% of HbR variance, and PC1 accounted for 50–54% and 42–44%",
  [pct(m, v, fn) for v in ["gsr", "pc1"] for m in ["hbo", "hbr"] for fn in [min, max]], "Spatial_Variance_Removed_25Hz.csv"),
 ("supplement", "mean Fisher z = .0124 for Audio (95% CI [.0072, .0184]), .0291 for Comic (95% CI [.0210, .0379]), .0346 for Horror (95% CI [.0248, .0457]). All three Wilcoxon tests survived FDR correction. Corresponding estimates before regression were .0123, .0308, .0430",
  sum([[one(MI, chromophore="HbO", version="own motion regressed out", film=f).isc, 95]
       + [one(MI, chromophore="HbO", version="own motion regressed out", film=f)[k] for k in ["ci_low", "ci_high"]] for f in FILMS], [])
  + [one(MI, chromophore="HbO", version="unchanged", film=f).isc for f in FILMS], "analysis/results/motion_isc.csv"),
 ("supplement", "friends had higher WTC during Comic (+.01056; FDR-adjusted p = .05047), whereas strangers had higher WTC during Horror (−.01139; FDR-adjusted p = .05047)",
  [q3f("hbo", "own_motion44", 0, "Comedy").delta, q3f("hbo", "own_motion44", 0, "Comedy").q_fdr, q3f("hbo", "own_motion44", 0, "Horror").delta,
   q3f("hbo", "own_motion44", 0, "Horror").q_fdr], "Q3_Familiarity_All_Motion_Trim_25Hz.csv (own_motion44)"),
 ("supplement", "and sign-flip p = .0001 throughout", [max(q1("hbr", f, "p_signflip") for f in FILMS)], "analysis/results/q1_isc.csv"),
 ("supplement", "Directional one-sided p values for Audio, Comic and Horror are .3128, .000012 and .1057",
  [mc("rawQ2", "hbr", f).p_one_greater for f in FILMS], "Monte_Carlo_1million_Precision_Check.csv"),
 ("supplement", "own-motion q3/q6 = .02597/.05195, whereas the motion-coupling-adjusted q3/q6 = .00030/.00060",
  [mc("clean60", "hbr", "Comedy").q_fdr3, mc("clean60", "hbr", "Comedy").q_fdr6, one(CPL, marker="hbr", film="Comedy", trim_s=60).q_fdr,
   one(CPL, marker="hbr", film="Comedy", trim_s=60).q_joint], "Monte_Carlo_1million_Precision_Check.csv; Motion_Coupling_Adjusted_25Hz.csv"),
 ("supplement", "own-motion q was .06480 and the coupling-adjusted q was .00120",
  [one(Q2O, version="clean88", marker="hbr", trim_s=60, film="Comedy").p_FDR_24all, one(CPL, marker="hbr", film="Comedy", trim_s=60).q_all24],
  "Q2_Official_PyWavelets25Hz.csv; Motion_Coupling_Adjusted_25Hz.csv (24-test families)"),
 ("supplement", "(FDR-adjusted p = .0091), but the Comic Rayleigh test did not survive correction (p = .0556",
  [ray("raw92", "hbr", "Comedy", "vtest_p_q3"), ray("raw92", "hbr", "Comedy", "rayleigh_p_q3")], "Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv"),
 ("supplement", "friends 22–24, strangers 18–24. Overall, 80/92 participants retained all 24 channels; real dyads and pseudo-dyads each averaged 23.46 shared channels",
  [QP[QP.group == "friend"].channels_kept.min(), QP[QP.group == "friend"].channels_kept.max(), QP[QP.group == "stranger"].channels_kept.min(),
   QP[QP.group == "stranger"].channels_kept.max(), 92 * qs("all", "participant fully retained 24 channels"), 92, 24, qs("all", "real dyad shared channels")],
  "Quality_Participant_Level.csv; Quality_Summary.csv"),
 ("supplement", "standardized MDE is approximately d = .85 (uncorrected), .99 (three tests) and 1.07 (six tests)",
  [pw[pw.family == k].standardized_MDE.max() for k in ["single", "Bonferroni3", "Bonferroni6"]], "Power_Sensitivity.csv (largest over the six comparisons)"),
]
assert round(qs("all", "pseudo pair shared channels (descriptive)"), 2) == round(qs("all", "real dyad shared channels"), 2)   # "each averaged 23.46"
assert rd(U / "IMU_RealPseudo_25Hz.csv").query("trim_s == 0").q_fdr.max() < .001     # "adjusted p < .001 at zero trim"
pd.DataFrame([dict(document=d, text=t, value_index=i, value=v, source=src) for d, t, vals, src in TEXT for i, v in enumerate(vals)]) \
  .to_csv(OUT / "text_values.csv", index=False, float_format="%.12g")

pd.DataFrame(sources).to_csv(OUT / "sources.csv", index=False)
print("wrote", len(sources), "tables to", OUT)
