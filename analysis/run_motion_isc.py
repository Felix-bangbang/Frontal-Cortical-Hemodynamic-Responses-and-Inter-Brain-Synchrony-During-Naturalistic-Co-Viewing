"""Motion control for Q1 at 25 Hz: pairwise ISC of HbO (or HbR) unchanged and with each participant's own
motion regressed out, in the 44 dyads with working IMUs (Supplementary Tables S6 and S12).

Own-motion regression: least squares on the seven IMU regressors of motion.py plus an intercept, per
channel and film (motion.remove_motion). ISC as isc.pairwise_isc.

Writes results/isc_motion_hbo.npz (or isc_motion_hbr.npz): for each film and version ("{film}_unchanged",
"{film}_cleaned"), channels x participants x participants of Fisher z, plus the participant ids.

    python run_motion_isc.py [hbr]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one thread per worker; parallelism is across jobs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys

import numpy as np

import config as C
from data import load_films
from isc import pairwise_isc
from motion import prepare_motion, remove_motion

if __name__ == "__main__":
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    chromophore = sys.argv[1] if len(sys.argv) > 1 else "hbo"
    films = load_films(chromophore)
    m = prepare_motion(films)
    good, partner, info, out = m["good"], m["partner"], m["info"], {}
    for film in C.FILMS:
        x = films[film]["data"][m["keep"]]
        reg = m["reg"][film]
        clean = np.empty_like(x)
        for i in range(len(x)):
            clean[i] = remove_motion(x[i], reg[i])[0]
        out[f"{film}_unchanged"] = pairwise_isc(x, good, partner)
        out[f"{film}_cleaned"] = pairwise_isc(clean, good, partner)
    out["ids"] = np.array([p["id"] for p in info])
    np.savez_compressed(C.RESULTS / f"isc_motion_{chromophore}.npz", **out)
    print("done")
