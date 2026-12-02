# Trinity hyperscanning fNIRS: friends and strangers watching films

Analysis code for the paper on shared responses and partner coherence in 46 dyads (23 friend and 23 stranger pairs,
92 participants) who watched an audio story, a comedy and a horror film together while frontal fNIRS was recorded
from both partners. Every analysis runs on the native 25 Hz signals.

| Folder | Contents |
|---|---|
| [`analysis/`](analysis/) | all analysis code (preprocessing, 25 Hz wavelet coherence and phase, ISC, motion control, statistics), metadata, and every output including pair-level CSVs (`results/pairs/`) |
| [`paper/`](paper/) | Tables 1-5 and S1-S23 and the numbers quoted in the text, as CSVs with unrounded values and their source files |

## Reproducing

```bash
uv sync                      # Python 3.12 environment pinned in uv.lock (PyWavelets 1.8.0)
uv run sh reproduce.sh       # everything from the recordings (about 7 h on 10 cores)
uv run sh reproduce.sh stats # statistics and tables from the saved 25 Hz matrices (about 1 min)
```

The participant recordings are not included. Put the 92 `.snirf` files in `Data/friend/` and `Data/stranger/` at the
repository root. Participant-level caches (`analysis/work/`) stay local and are ignored by git.

Random draws (re-matchings, bootstrap resamples, sign flips) use fixed seeds, so every rerun gives identical numbers.
