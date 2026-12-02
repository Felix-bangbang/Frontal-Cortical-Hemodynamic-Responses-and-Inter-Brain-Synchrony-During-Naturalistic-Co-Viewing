# Statistics on the 25 Hz outputs

```bash
uv run sh run_statistics.sh    # refresh.py, batch05/run_batch05.py, additional.py (under 1 min); needs ../../analysis/results/quality.csv
```

Two-sided re-matching tests use derangements of the B participants (each participant used once, nobody with the real
partner); confidence intervals are 95% percentile intervals over 20,000 intact-dyad resamples stratified by familiarity
(and by presentation order for order-matched analyses). FDR is Benjamini-Hochberg within the families named in each file.

| File | Script | Contents | Paper |
|---|---|---|---|
| `updated_results/Q2_Latin_Matched_25Hz.csv` | `refresh.py` | re-matching restricted to the same presentation order, per stimulus and direct contrasts | S3 |
| `updated_results/Q2_Within_Familiarity_25Hz.csv`, `Q2_Familiarity_Interaction_25Hz.csv` | `refresh.py` | real vs pseudo within friends and within strangers; their difference (group-label permutation) | S18 |
| `updated_results/Rest_Talk_Slots_25Hz.csv` | `refresh.py` | real vs pseudo in the central 250 s of rest, free-interaction and viewing-position blocks | S19 |
| `updated_results/Film250_vs_Rest_25Hz.csv` | `refresh.py` | stimulus minus rest, order-matched | S20 |
| `updated_results/Film250_Session_Shift_25Hz.csv` | `refresh.py` | change between viewing positions: real dyads (paired Wilcoxon), real minus pseudo, friends minus strangers | S23 |
| `updated_results/Q2_Unadjusted44_25Hz.csv` | `refresh.py` | real vs pseudo in the 44 IMU dyads without motion adjustment, every trim | S7, S11; Figure 4A |
| `updated_results/Motion_Coupling_Adjusted_25Hz.csv` | `refresh.py` | real vs pseudo after regressing pair WTC on pair motion coherence (slope refitted in every resample) | S7, S11; Figure 4A |
| `updated_results/IMU_RealPseudo_25Hz.csv` | `refresh.py` | motion coherence, real vs pseudo | supplement text |
| `updated_results/Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv` | `refresh.py` | real-dyad phase: mean angle, R-bar, Rayleigh and V tests; R-bar and mean cosine vs equal-size pseudo samples (raw92, clean88) | Tables 5, S14, S15 |
| `updated_results/Q4_25Hz_Phase_Contrasts.csv`, `Q4_25Hz_Phase_Familiarity.csv` | `refresh.py` | phase features real vs pseudo and friends vs strangers (18-test families) | supplement text |
| `updated_results/Q3_Familiarity_All_Motion_Trim_25Hz.csv` | `additional.py` | friends vs strangers (Mann-Whitney, bootstrap CI and 98.33% Bonferroni CI, pooled rows) for every trim and motion version | Tables 4, S5, S8, S13; Figure 5 |
| `updated_results/Q3_Channel_Level_25Hz.csv` | `additional.py` | friends vs strangers per channel (72-test families) | supplement text |
| `updated_results/Monte_Carlo_1million_Precision_Check.csv` | `additional.py` | 1,000,000-re-matching p (two- and one-sided) and q for the key families: real vs pseudo at 0 s, direct contrasts, own motion at 60 s, stimulus minus rest | Tables 2, 3, S2, S7, S10, S11, S17, S20 |
| `batch05/results/Effect_Uncertainty.csv`, `TOST_Margin_Sensitivity.csv` | `batch05/run_batch05.py` | jackknife (Q2) and Welch (Q3) SE, t intervals; TOST at four margins | S21 |
| `batch05/results/Bayes_Factor_Sensitivity.csv`, `Power_Sensitivity.csv` | `batch05/run_batch05.py` | Bayes factors under several priors; minimum detectable differences | S22 |
| `batch05/results/Quality_*.csv`, `Latin_Square_Distribution.csv` | `batch05/run_batch05.py` | signal quality by familiarity; presentation orders per group | S16; Methods |
| `updated_results/Matrix_Integrity_Audit.csv`, `Native_vs_Spatial_Raw_25Hz.csv` | `refresh.py` | checks: channel files re-averaged to the merged matrices; native vs spatial-module raw matrices | |

`batch05/inputs/` is written by `refresh.py` (matrices) and copied from `../../analysis/results/quality.csv` and
`../01_native25/metadata/good_92x24.npy`.
