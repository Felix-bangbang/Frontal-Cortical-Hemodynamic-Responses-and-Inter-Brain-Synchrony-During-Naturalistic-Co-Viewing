#!/bin/sh
# Every number of the paper, from the 92 .snirf recordings in Data/friend and Data/stranger.
#
#   uv sync                      # Python 3.12 environment pinned in uv.lock (PyWavelets 1.8.0)
#   uv run sh reproduce.sh       # all steps (about 7 h on 10 cores; the wavelet steps take most of it)
#   uv run sh reproduce.sh stats # statistics and tables only, from the saved 25 Hz matrices (about 1 min)
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
H="$ROOT/Reviewer_Revision_25Hz_Handover"
W=${WORKERS:-8}

if [ "${1:-all}" = "all" ]; then
    # recordings, flat, where the 25 Hz modules read them (links only; recordings are not part of the repository)
    for d in "$H/01_native25/raw" "$H/02_spatial25/raw"; do
        mkdir -p "$d"
        for f in "$ROOT"/Data/*/*.snirf; do ln -sf "$f" "$d/$(basename "$f")"; done
    done
    # 1. native 25 Hz WTC (raw 46 dyads and own-motion-regressed 44 dyads, four boundary trims), phase,
    #    rest / talk / film slots and IMU coherence
    cd "$H/01_native25"
    python code/check_environment.py
    python code/prepare_25hz.py --workers "$W"
    python code/validate_25hz_official.py
    python code/compute_25hz_chunks.py --films Audio,Comedy,Horror --types hbo,hbr --analyses raw92,clean88 --channels all --workers "$W" --step 8
    python code/check_25hz_completeness.py
    python code/aggregate_official.py --nperm 100000 --nboot 20000
    for kind in phase rest motion; do
        [ "$kind" = phase ] || python code/extra25.py prepare --kind "$kind" --workers "$W"
        python code/extra25.py compute --kind "$kind" --workers "$W"
        python code/extra25.py merge --kind "$kind"
    done
    # 2. spatial (GSR, PC1), 0.02-0.08 Hz and window checks; 25 Hz pseudo-dyad ISC
    cd "$H/02_spatial25"
    python code/prepare_spatial.py --zip-dir "$ROOT/Data" --workers "$W"
    python code/q1_spatial.py
    python code/wtc_spatial.py --rate 25 --backend official --workers "$W"
    python code/aggregate_wtc.py --rate 25 --backend official --nperm 100000 --nboot 20000
    # 3. motion-regressed ISC, channel quality, metadata check (repository pipeline)
    cd "$ROOT/analysis"
    python check_handover_metadata.py
    python write_quality.py
    python run_motion_isc.py
    python run_motion_isc.py hbr
fi

cd "$ROOT/analysis"
python stats_q1.py
python stats_motion_isc.py
cd "$H/04_statistics"
sh run_statistics.sh
cd "$ROOT/analysis"
python export_pairs.py
cd "$ROOT/paper"
python make_tables.py
echo "done: paper/tables/*.csv, analysis/results/pairs/*.csv"
