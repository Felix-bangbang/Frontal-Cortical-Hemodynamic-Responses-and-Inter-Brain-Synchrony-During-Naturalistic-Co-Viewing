#!/bin/sh
# Preparation: native-25 Hz caches, add-on caches, spatial caches, Q1 spatial, and the wavelet validations.
set -e
PY=/Users/mark/Hyperscanning_Frontiers/.venv/bin/python
H=/Users/mark/Hyperscanning_Frontiers/Reviewer_Revision_25Hz_Handover
step() { name=$1; shift; s=$(date +%s); "$@" > "$H/logs/$name.log" 2>&1; echo "$name $(( $(date +%s) - s )) s" >> "$H/logs/timings.txt"; }
cd $H/01_native25
uv pip freeze --python $PY > environment_freeze.txt
step native_prepare $PY code/prepare_25hz.py --workers 8
step native_validate $PY code/validate_25hz_official.py
step extra_prepare_rest $PY code/extra25.py prepare --kind rest --workers 8
step extra_prepare_motion $PY code/extra25.py prepare --kind motion --workers 8
cd $H/02_spatial25
step spatial_prepare $PY code/prepare_spatial.py --zip-dir /nonexistent --workers 8
step spatial_q1 $PY code/q1_spatial.py
step spatial_validate $PY code/wtc_spatial.py --rate 25 --backend official --validate-only
echo PREP_DONE >> $H/logs/timings.txt
