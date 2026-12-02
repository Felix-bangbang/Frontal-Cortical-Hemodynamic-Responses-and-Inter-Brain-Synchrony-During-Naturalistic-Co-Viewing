# 25 Hz wavelet pipeline and statistics

Wavelet transform coherence (WTC) and phase at the native ~25 Hz rate with PyWavelets 1.8.0 (complex Morlet, 64 scales
over 0.02-0.10 Hz, Grinsted time and scale smoothing, cone-of-influence masking; one dyad score = Fisher z of the mean
squared coherence over 50-s windows in 1-s steps, averaged over the channels valid in both partners). Run order:
`../reproduce.sh`. Folders `raw/`, `cache*/` and `chunks/` hold participant-level signals; they stay local.

| Step | Code | Output | Paper |
|---|---|---|---|
| Native WTC, 46 dyads unchanged (raw92) and 44 IMU dyads with own motion regressed out (clean88), trims 0/30/60/120 s | `01_native25/code/prepare_25hz.py`, `compute_25hz_chunks.py`, `aggregate_official.py` | `01_native25/channel/` (per channel), `official_results/*_matrix_25Hz.npz`, `Q2_Official_PyWavelets25Hz.csv` (re-matching p over 100,000 draws, dyad-bootstrap CI, FDR families, pooled rows), `Direct_Stimulus_Contrasts25Hz.csv` | Tables 2, 3, S2, S7, S10, S11, S17; Figures 3, 4A, 5 |
| Phase, rest / talk / 250-s film slots, IMU coherence | `01_native25/code/extra25.py` | `extra25_channels/`, `extra25_results/` | Tables 5, S14, S15, S19, S20, S23; Figure 6 |
| GSR, PC1, 0.02-0.08 Hz refiltering, 100 s / 150 s / whole-block summaries | `02_spatial25/code/prepare_spatial.py`, `wtc_spatial.py`, `aggregate_wtc.py` | `02_spatial25/wtc_channels/`, `results/WTC_official_25Hz/Q2_Sensitivity_CI.csv`, `Q2_matrices.npz` | Table S4; Figure 4B |
| Pseudo-dyad ISC (raw, GSR, PC1) | `02_spatial25/code/q1_spatial.py` | `02_spatial25/results/Q1_Spatial_25Hz_*` (summaries are in `../analysis/results/q1_isc.csv`) | Tables 1, S1, S9; Figure 2 |
| Statistics on these outputs | `04_statistics/` | see [`04_statistics/README.md`](04_statistics/README.md) | |

Checks written by the code (not results): `01_native25/status/`, `environment_freeze.txt`, `02_spatial25/results/WTC_Internal_Validation_official_25Hz.csv`
(batched vs direct coherence), `04_statistics/updated_results/Matrix_Integrity_Audit.csv` (every channel file re-averaged to
the merged matrices) and `Native_vs_Spatial_Raw_25Hz.csv` (native vs spatial-module raw matrices). `logs/` holds the run logs.

Table S4's raw rows come from the spatial module's channel-demeaned reference run, which shares its re-matchings and
bootstrap draws with the GSR, PC1 and sub-band versions; they are a different specification from the native raw run of Table 2.
