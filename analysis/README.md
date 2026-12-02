# Preprocessing, motion-regressed ISC, Q1 summaries and pair tables

Run from `analysis/` (or all steps in order with `../reproduce.sh`).

```bash
uv run python check_handover_metadata.py  # handover metadata vs the recordings                          (about 1 min)
uv run python write_quality.py            # channel SCI per participant -> results/quality.csv           (about 1 min)
uv run python run_motion_isc.py           # HbO ISC unchanged and own-motion-regressed, 44 IMU dyads, 25 Hz (a few min)
uv run python run_motion_isc.py hbr       # the same for HbR
uv run python stats_motion_isc.py         # Tables S6, S12 -> results/motion_isc.csv
uv run python stats_q1.py                 # Table 1, S1, S9 -> results/q1_isc.csv (needs the spatial module's Q1 run)
uv run python export_pairs.py             # pair-level CSVs -> results/pairs/ (needs the 25 Hz outputs)
```

| File | What it does |
|---|---|
| `config.py` | paths and settings (SCI threshold, filter band, Latin-square orders, headset roles, sign-flip count and seed) |
| `data.py` | preprocessing per recording: optical density, scalp coupling index (SCI), TDDR, modified Beer-Lambert law (PPF 6), 0.02-0.10 Hz FIR; films cut at each participant's onset marker to a common length |
| `motion.py` | IMU regressors (three tilt axes, accelerometer and gyroscope energy, and the two energies 6 s earlier, all 0.02-0.10 Hz) and own-motion regression |
| `isc.py` | pairwise ISC: Fisher z of the Pearson correlation per channel, without real partners or channels failing SCI |
| `stats.py` | FDR, sign-flip test and participant-level ISC summary (Wilcoxon, rank-biserial r) |
| `run_motion_isc.py`, `stats_motion_isc.py` | ISC before and after own-motion regression in the 44 dyads with working IMUs (stratified intact-dyad bootstrap CI) |
| `stats_q1.py` | Q1 summaries from the 25 Hz spatial module's ISC matrices and bootstrap draws, including the pooled rows and sign-flip p |
| `write_quality.py` | SCI of every channel per participant, channels kept, median SCI (input of Table S16) |
| `check_handover_metadata.py` | checks the 25 Hz pipeline's participant list, block boundaries, 44-dyad IMU subset, film lengths and SCI mask against the recordings |
| `export_pairs.py` | one row per pair of the 25 Hz matrices (see below), checked to read back to the matrices |

## results/

| File | Contents |
|---|---|
| `q1_isc.csv` | pseudo-dyad ISC per film (and pooled), chromophore and spatial version: mean, 95% CI, median, n positive, rank-biserial r, Wilcoxon p and q, sign-flip p |
| `motion_isc.csv`, `isc_motion_*.npz` | motion-control ISC (Tables S6, S12) and its pairwise matrices |
| `quality.csv` | channel SCI per participant |
| `pairs/wtc_pairs.csv` | every A x B pair, film, HbO/HbR, version (raw92: 46 dyads unchanged; clean88: 44 dyads, own motion regressed out) and trim (0/30/60/120 s): absolute WTC (Fisher z) and shared channels |
| `pairs/motion_pairs.csv` | 44 x 44 pairs per film and trim: unchanged, own-motion-regressed and coupling-adjusted WTC, motion coherence and the coupling slope |
| `pairs/phase_pairs.csv` | every pair (0 s): coherence-weighted phase features and 12-bin histogram |
| `pairs/wtc_channels.csv` | every pair and channel (0 s) |
| `pairs/spatial_pairs.csv` | every pair for raw / GSR / PC1 / 0.02-0.08 Hz (50 s) and raw 100 s / 150 s / whole block |
| `pairs/block_pairs.csv` | every pair for the central 250 s of each rest, free-interaction and viewing-position block |
| `pairs/isc_pairs.csv` | every non-partner pair of participants: ISC for the 92 participants (raw, GSR, PC1) and the 44 IMU dyads (unchanged, own motion regressed out) |

Pseudo-dyads are pairs of participants from different dyads. In the A x B tables `kind` marks the 46 real dyads.
