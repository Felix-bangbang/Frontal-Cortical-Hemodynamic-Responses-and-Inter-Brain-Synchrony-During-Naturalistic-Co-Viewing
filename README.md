# Trinity hyperscanning fNIRS: friends and strangers watching films

Analysis code for the paper on shared responses and partner coherence in 46 dyads (23 friend and 23 stranger pairs,
92 participants) who watched an audio story, a comedy and a horror film together while frontal fNIRS was recorded
from both partners. Every analysis runs on the native 25 Hz signals; every number in the manuscript and supplement is
in [`paper/tables/`](paper/tables/), each traced to the output file it is read from.

| Folder | Contents |
|---|---|
| [`Reviewer_Revision_25Hz_Handover/`](Reviewer_Revision_25Hz_Handover/) | the 25 Hz wavelet pipeline (WTC, phase, rest / talk / film slots, IMU coherence; spatial and frequency checks; 25 Hz ISC) and the statistics on its outputs (`04_statistics/`) |
| [`analysis/`](analysis/) | preprocessing and motion regression shared with the pipeline above, motion-regressed ISC, Q1 summaries, channel quality, metadata check, and pair-level CSV export (`results/pairs/`) |
| [`paper/`](paper/) | Tables 1-5 and S1-S23 and the numbers in the text, as CSVs (`tables/`); check of a manuscript draft against them |

## Reproducing

```bash
uv sync                      # Python 3.12 environment pinned in uv.lock (PyWavelets 1.8.0)
uv run sh reproduce.sh       # everything from the recordings (about 7 h on 10 cores)
uv run sh reproduce.sh stats # statistics and tables from the saved 25 Hz matrices (about 1 min)
```

The participant recordings are not included. Put the 92 `.snirf` files in `Data/friend/` and `Data/stranger/` at the
repository root. Participant-level time series and caches (`*/raw/`, `*/cache*/`, `*/chunks/`) stay local and are
ignored by git.

Random draws (re-matchings, bootstrap resamples, sign flips) use fixed seeds, so every rerun gives identical numbers.
