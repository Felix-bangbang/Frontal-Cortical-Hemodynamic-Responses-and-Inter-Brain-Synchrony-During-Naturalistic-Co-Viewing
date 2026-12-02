#!/bin/sh
# Every number of the paper, from the 92 .snirf recordings in Data/friend and Data/stranger.
#
#   uv sync                      # Python 3.12 environment pinned in uv.lock (PyWavelets 1.8.0)
#   uv run sh reproduce.sh       # all steps (about 7 h on 10 cores; the wavelet steps take most of it)
#   uv run sh reproduce.sh stats # statistics and tables only, from the saved 25 Hz matrices (about 1 min)
#
# All scripts are in analysis/; participant-level caches go to analysis/work/ (not part of the repository).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
W=${WORKERS:-8}
cd "$ROOT/analysis"

if [ "${1:-all}" = "all" ]; then
    python check_metadata.py
    python write_quality.py
    # native 25 Hz WTC (46 dyads unchanged, 44 with own motion regressed out; trims 0/30/60/120 s)
    python wtc25/check_environment.py
    python wtc25/prepare_25hz.py --workers "$W"
    python wtc25/validate_25hz_official.py
    python wtc25/compute_25hz_chunks.py --films Audio,Comedy,Horror --types hbo,hbr --analyses raw92,clean88 --channels all --workers "$W" --step 8
    python wtc25/check_25hz_completeness.py
    python wtc25/aggregate_official.py --nperm 100000 --nboot 20000
    # phase, rest / talk / film slots, IMU coherence
    for kind in phase rest motion; do
        [ "$kind" = phase ] || python wtc25/extra25.py prepare --kind "$kind" --workers "$W"
        python wtc25/extra25.py compute --kind "$kind" --workers "$W"
        python wtc25/extra25.py merge --kind "$kind"
    done
    # spatial (GSR, PC1), 0.02-0.08 Hz and window checks; 25 Hz pseudo-dyad ISC
    python wtc25/prepare_spatial.py --workers "$W"
    python wtc25/q1_spatial.py
    python wtc25/wtc_spatial.py --rate 25 --backend official --workers "$W"
    python wtc25/aggregate_wtc.py --rate 25 --backend official --nperm 100000 --nboot 20000
    # motion-regressed ISC
    python run_motion_isc.py
    python run_motion_isc.py hbr
fi

python stats_q1.py
python stats_motion_isc.py
sh statistics/run_statistics.sh
python export_pairs.py
cd "$ROOT/paper"
python make_tables.py
echo "done: paper/tables/*.csv, analysis/results/"
