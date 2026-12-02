"""Settings for the scripts in analysis/. Every script imports this file as C. The wavelet settings of the 25 Hz
pipeline are in ../Reviewer_Revision_25Hz_Handover/*/code/config.py."""
from pathlib import Path

# --- folders --------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Data"            # contains friend/ and stranger/ folders of .snirf files
RESULTS = HERE / "results"             # every output is written here
# outputs of the 25 Hz pipeline (channel-averaged A x B matrices, metadata)
NATIVE25 = HERE.parent / "Reviewer_Revision_25Hz_Handover" / "01_native25"
EXCLUDE_DYADS: list = []               # e.g. ["friend_07"]; empty = analyse all dyads

# --- preprocessing --------------------------------------------------------------
SCI_MIN = 0.7            # channels with scalp coupling index below this are dropped
PPF = 6.0                # partial pathlength factor for the modified Beer-Lambert law
BAND = (0.02, 0.10)      # Hz; band-pass filter of the haemoglobin and IMU signals

# --- design ---------------------------------------------------------------------
FILMS = ["Audio", "Comedy", "Horror"]
# film order for each Latin-square code in the file name (<group>_<NN>_<device>_<latin>.snirf)
LATIN = {1: ["Comedy", "Audio", "Horror"], 2: ["Comedy", "Horror", "Audio"], 3: ["Horror", "Comedy", "Audio"],
         4: ["Audio", "Comedy", "Horror"], 5: ["Horror", "Audio", "Comedy"], 6: ["Audio", "Horror", "Comedy"]}
DEVICE_ROLE = {"215": "A", "330": "B"}             # headset serial number -> role in the dyad

# --- tests ----------------------------------------------------------------------
N_PERMUTATIONS = 10000   # sign flips for the ISC sign-flip test
PERM_SEED = 2026
