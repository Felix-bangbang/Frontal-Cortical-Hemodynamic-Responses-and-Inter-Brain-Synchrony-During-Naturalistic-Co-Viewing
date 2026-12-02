#!/bin/sh
set -eu
cd "$(dirname "$0")"
python refresh.py
python batch05/run_batch05.py
python additional.py
