"""Check the metadata of the returned 25 Hz modules (C.NATIVE25/metadata) against the recordings, with the
repository's own rules:

  participants_sorted.csv     id, dyad, group, role and Latin code from the file names (data.list_participants);
                              n_good = channels with SCI >= C.SCI_MIN (data.preprocess); sampling rate
  segment_metadata_new.csv    film blocks = the H / L markers (data.film_onsets) with the stimulus from the
                              Latin code; Rest1 = start of the recording to the first film; Talk1 / Talk2 =
                              between films; Rest2 = end of the last film to the end of the recording
  participants_motion_88.csv  everyone except the dyads with a flat IMU (motion.load_imu, as prepare_motion)
  film_lengths.json           common film length = shortest film over the 92 recordings (as data.load_films)
  good_92x24.npy              the SCI channel mask (as data.preprocess)

Prints one line per check and stops with an error on the first mismatch.

    python check_handover_metadata.py
"""
import json

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.preprocessing.nirs import optical_density, scalp_coupling_index

import config as C
from data import film_onsets, list_participants
from motion import load_imu

META = C.NATIVE25 / "metadata"
TOL = 1e-3          # seconds; marker times are stored to the microsecond in the metadata


def record(person):
    """SCI mask, sampling rate, film markers, recording end and IMU flatness of one recording."""
    raw = mne.io.read_raw_snirf(str(person["path"]), preload=True, verbose="error")
    sci = scalp_coupling_index(optical_density(raw, verbose="error"), verbose="error")
    accel, _ = load_imu(person["path"])
    return dict(id=person["id"], good=np.minimum(sci[0::2], sci[1::2]) >= C.SCI_MIN, fs=raw.info["sfreq"],
                films=film_onsets(raw, person["latin"]), end=raw.n_times / raw.info["sfreq"],
                flat=np.std(accel, axis=1).max() < 1e-9)


if __name__ == "__main__":
    people = {p["id"]: p for p in list_participants()}
    recs = {r["id"]: r for r in Parallel(n_jobs=-1)(delayed(record)(p) for p in people.values())}

    part = pd.read_csv(META / "participants_sorted.csv")
    assert sorted(part.id) == sorted(people) and len(part) == 92
    for r in part.itertuples():
        p, q = people[r.id], recs[r.id]
        assert (r.dyad, r.group, r.role, r.latin) == (p["dyad"], p["group"], p["role"], p["latin"]), r.id
        assert r.n_good == q["good"].sum() and abs(r.fs_original - q["fs"]) < 1e-6, r.id
    print("participants_sorted.csv: ids, dyads, groups, roles, Latin codes, n_good and sampling rates match")

    good = np.load(META / "good_92x24.npy")
    assert np.array_equal(good, np.array([recs[i]["good"] for i in part.id]))
    print("good_92x24.npy: identical to the repository SCI mask")

    seg = pd.read_csv(META / "segment_metadata_new.csv")
    worst = 0.0
    for pid, s in seg.groupby("id"):
        q = recs[pid]
        order = C.LATIN[people[pid]["latin"]]
        on = [q["films"][f][0] for f in order]
        off = [q["films"][f][0] + q["films"][f][1] for f in order]
        expect = {"Rest1": ("Rest1", 0.0, on[0]), "Film1": (order[0], on[0], off[0]), "Talk1": ("Talk1", off[0], on[1]),
                  "Film2": (order[1], on[1], off[1]), "Talk2": ("Talk2", off[1], on[2]),
                  "Film3": (order[2], on[2], off[2]), "Rest2": ("Rest2", off[2], q["end"])}
        assert sorted(s.block) == sorted(expect), pid
        for r in s.itertuples():
            stim, a, b = expect[r.block]
            assert r.stimulus == stim, (pid, r.block)
            worst = max(worst, abs(r.start_s - a), abs(r.stop_s - b))
    assert worst < TOL, worst
    print(f"segment_metadata_new.csv: 7 blocks x 92 recordings; stimuli match the Latin codes; "
          f"largest boundary difference {worst * 1000:.3f} ms")

    flat = {i.rsplit("_", 1)[0] for i, q in recs.items() if q["flat"]}
    keep = sorted(i for i in people if i.rsplit("_", 1)[0] not in flat)
    m88 = pd.read_csv(META / "participants_motion_88.csv")
    assert sorted(m88.id) == keep and len(keep) == 88
    print(f"participants_motion_88.csv: the 88 participants outside the flat-IMU dyads {sorted(flat)}")

    lengths = json.loads((META / "film_lengths.json").read_text())
    common = {f: min(int(round(q["films"][f][1] * q["fs"])) for q in recs.values()) for f in C.FILMS}
    assert lengths == common, (lengths, common)
    print(f"film_lengths.json: {lengths} = the repository's common film lengths")
