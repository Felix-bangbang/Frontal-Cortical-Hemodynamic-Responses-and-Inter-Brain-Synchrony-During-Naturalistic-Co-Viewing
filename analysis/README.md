# Analysis

Every script runs from this folder (`cd analysis`); `../reproduce.sh` runs them all in order. The recordings are read
from `../Data/friend/` and `../Data/stranger/`. Participant-level caches and chunk files are written to `work/`, which
stays local.

## Run order

```bash
python check_metadata.py              # metadata/ vs the recordings (participants, blocks, IMU subset, film lengths, SCI mask)
python write_quality.py               # channel SCI per participant -> results/quality.csv
# 25 Hz wavelet coherence (about 7 h on 10 cores)
python wtc25/check_environment.py
python wtc25/prepare_25hz.py --workers 8
python wtc25/validate_25hz_official.py
python wtc25/compute_25hz_chunks.py --films Audio,Comedy,Horror --types hbo,hbr --analyses raw92,clean88 --channels all --workers 8 --step 8
python wtc25/check_25hz_completeness.py
python wtc25/aggregate_official.py --nperm 100000 --nboot 20000
python wtc25/extra25.py compute --kind phase --workers 8 && python wtc25/extra25.py merge --kind phase
python wtc25/extra25.py prepare --kind rest --workers 8 && python wtc25/extra25.py compute --kind rest --workers 8 && python wtc25/extra25.py merge --kind rest
python wtc25/extra25.py prepare --kind motion --workers 8 && python wtc25/extra25.py compute --kind motion --workers 8 && python wtc25/extra25.py merge --kind motion
python wtc25/prepare_spatial.py --workers 8
python wtc25/q1_spatial.py
python wtc25/wtc_spatial.py --rate 25 --backend official --workers 8
python wtc25/aggregate_wtc.py --rate 25 --backend official --nperm 100000 --nboot 20000
# motion-regressed ISC
python run_motion_isc.py
python run_motion_isc.py hbr
# statistics (about 1 min)
python stats_q1.py
python stats_motion_isc.py
sh statistics/run_statistics.sh
python export_pairs.py
```

## Methods in brief

- **Preprocessing** (`data.py`, `wtc25/prepare_25hz.py`, `wtc25/prepare_spatial.py`): optical density, scalp coupling
  index (channels kept if the worse wavelength has SCI >= .70, one whole-session mask), TDDR, modified Beer-Lambert law
  (PPF 6), zero-phase 0.02-0.10 Hz FIR on the continuous recording; blocks cut at each participant's onset markers to
  common lengths (14,979 samples for audio and comic, 14,985 for horror).
- **Own-motion regression** (`motion.py`): least squares on three band-passed accelerometer axes, accelerometer and
  gyroscope energy and the two energies 6 s earlier, per channel and block, in the 44 dyads with working IMUs.
- **WTC** (`wtc25/`): PyWavelets 1.8.0 complex Morlet, 64 scales over 0.02-0.10 Hz, Grinsted time and scale smoothing,
  cone-of-influence masking; a dyad score is the Fisher z of the mean squared coherence over 50-s windows in 1-s steps,
  averaged over channels valid in both partners, for every A x B pair (46 x 46; 44 x 44 after motion regression) and
  boundary trims of 0, 30, 60 and 120 s. Phase: coherence-weighted cross-spectrum phase per pair.
- **Spatial and frequency checks** (`wtc25/prepare_spatial.py`, `wtc_spatial.py`, `aggregate_wtc.py`): global signal
  regression, removal of the first spatial principal component, refiltering to 0.02-0.08 Hz with 64 scales over that
  band, and 100 s, 150 s and whole-block summaries. Their raw rows come from this module's channel-demeaned reference,
  which shares re-matchings and bootstrap draws with the adjusted versions (Table S4).
- **ISC** (`isc.py`, `wtc25/q1_spatial.py`): Fisher z of the Pearson correlation per channel and pair of participants,
  excluding real partners; each participant's mean over non-partners, Wilcoxon signed-rank test and a sign-flip test
  (participant means share pairs, so the sign flip respects that dependence).
- **Tests**: real vs pseudo by two-sided re-matching (derangements of the B participants: everyone used once, nobody with
  the real partner; 100,000 draws, 1,000,000 for the key families); friends vs strangers by Mann-Whitney on one value per
  real dyad; 95% percentile CIs from 20,000 intact-dyad resamples stratified by familiarity (and by presentation order
  for order-matched analyses); Benjamini-Hochberg FDR within the families named in each output. All seeds are fixed.

## Scripts

| Script | Writes | Paper |
|---|---|---|
| `wtc25/prepare_25hz.py`, `compute_25hz_chunks.py`, `aggregate_official.py` (+ `wtc25_core.py`, `coherence.py`, `wtc_config.py`, checks) | `results/native25/channel/`, `official_results/` (matrices, `Q2_Official_PyWavelets25Hz.csv` with pooled rows, `Direct_Stimulus_Contrasts25Hz.csv`) | Tables 2, 3, S2, S7, S10, S11, S17 |
| `wtc25/extra25.py` | `results/native25/extra25_channels/`, `extra25_results/` (phase, 250-s rest / talk / film slots, IMU coherence) | Tables 5, S14, S15, S19, S20, S23 |
| `wtc25/prepare_spatial.py`, `wtc_spatial.py`, `aggregate_wtc.py` | `results/spatial25/wtc_channels/`, `WTC_official_25Hz/` (`Q2_Sensitivity_CI.csv`, matrices) | Table S4 |
| `wtc25/q1_spatial.py`, `stats_q1.py` | `results/spatial25/Q1_Spatial_25Hz_*`, `Spatial_Variance_Removed_25Hz.csv`; `results/q1_isc.csv` | Tables 1, S1, S9 |
| `run_motion_isc.py`, `stats_motion_isc.py` (+ `motion.py`, `isc.py`, `data.py`, `stats.py`) | `results/isc_motion_*.npz`, `results/motion_isc.csv` | Tables S6, S12 |
| `statistics/refresh.py` | `results/statistics/updated_results/`: order-matched null, within-familiarity and interaction, rest / talk / film slots, stimulus minus rest, viewing-position change, unadjusted and motion-coupling-adjusted 44-dyad contrasts, IMU coupling, phase statistics; `batch05_inputs/` | Tables 5, S3, S7, S11, S14, S15, S18-S20, S23 |
| `statistics/additional.py` | `updated_results/`: friends vs strangers for every trim and motion version (with 98.33% Bonferroni CIs and pooled rows), channel-level familiarity, 1,000,000-re-matching p and q | Tables 2-4, S2, S5, S7, S8, S10, S11, S13, S17, S20 |
| `statistics/run_batch05.py` | `results/statistics/batch05/`: jackknife / Welch SE and t intervals, TOST, Bayes factors, power, signal quality, presentation orders | Tables S16, S21, S22 |
| `write_quality.py` | `results/quality.csv` (input of the signal-quality summaries) | Table S16 |
| `check_metadata.py` | (prints) metadata/ checked against the recordings | |
| `export_pairs.py` | `results/pairs/*.csv` (below) | |

Checks written by the code, not results: `results/native25/status/`, `environment_freeze.txt`,
`results/spatial25/WTC_Internal_Validation_official_25Hz.csv` (batched vs direct coherence),
`results/statistics/updated_results/Matrix_Integrity_Audit.csv` (every channel file re-averaged to the merged matrices) and
`Native_vs_Spatial_Raw_25Hz.csv`. `results/logs/` holds the logs of the wavelet runs.

## Pair-level tables (`results/pairs/`)

| File | Contents |
|---|---|
| `wtc_pairs.csv` | every A x B pair, film, HbO/HbR, version (raw92: 46 dyads unchanged; clean88: 44 dyads, own motion regressed out) and trim: absolute WTC (Fisher z) and shared channels |
| `motion_pairs.csv` | 44 x 44 pairs per film and trim: unchanged, own-motion-regressed and coupling-adjusted WTC, motion coherence, coupling slope |
| `phase_pairs.csv` | every pair (0 s): phase features and 12-bin histogram |
| `wtc_channels.csv` | every pair and channel (0 s) |
| `spatial_pairs.csv` | every pair for raw / GSR / PC1 / 0.02-0.08 Hz (50 s) and raw 100 s / 150 s / whole block |
| `block_pairs.csv` | every pair for the central 250 s of each rest, free-interaction and viewing-position block |
| `isc_pairs.csv` | every non-partner pair of participants: ISC for the 92 participants (raw, GSR, PC1) and the 44 IMU dyads |

In the A x B tables `kind` marks the 46 real dyads; all other pairs are pseudo-dyads.
