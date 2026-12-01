"""Central configuration: paths, random seed and modelling constants.

Every other module imports its constants from here so that an experiment can
be reproduced (or changed) by editing a single file.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# The project root is two levels above this file (src/promptfirewall/config.py).
# It can be overridden with the PROMPTFIREWALL_HOME environment variable.
ROOT = Path(os.environ.get("PROMPTFIREWALL_HOME", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

CORPUS_FILE = PROCESSED_DIR / "corpus.csv.gz"
NOTINJECT_FILE = PROCESSED_DIR / "external_notinject.csv"
GISKARD_FILE = PROCESSED_DIR / "external_giskard.csv"
MODEL_FILE = MODELS_DIR / "firewall.joblib"
METRICS_FILE = RESULTS_DIR / "metrics.json"
# manual reading of the clearest test errors (written by hand, summarised by the pipeline)
ERROR_REVIEW_FILE = ROOT / "docs" / "error_review.csv"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Dataset construction
# --------------------------------------------------------------------------
ALPACA_SAMPLE_SIZE = 6000      # benign everyday instructions sampled at random from Alpaca
ALPACA_HARD_NEGATIVES = 3000   # extra Alpaca instructions that contain attack "trigger" words
MAX_STORE_CHARS = 20000        # longer prompts are truncated when the corpus is stored
NEAR_DUP_THRESHOLD = 0.80      # cosine similarity above which two prompts share a group
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Labels
BENIGN, MALICIOUS = 0, 1
ATTACK_TYPES = ["jailbreak", "hijacking", "extraction"]   # typed attack classes
TYPE_DISPLAY = {
    "benign": "Benign",
    "jailbreak": "Jailbreak",
    "hijacking": "Instruction override (hijacking)",
    "extraction": "Data exfiltration (prompt extraction)",
    "generic": "Generic injection (untyped)",
}

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
WINDOW_CHARS = 2000            # the detector always looks at windows of this size
WINDOW_STRIDE = 1000           # overlap between consecutive windows
MAX_WINDOWS = 128              # safety bound; full coverage is kept up to ~129,000 characters
N_FOLDS = 5                    # cross-validation folds for hyper-parameter tuning
TARGET_FPR = 0.01              # operating point used for the BLOCK threshold
REVIEW_FPR = 0.05              # operating point used for the REVIEW threshold


def ensure_dirs() -> None:
    """Create every output directory used by the project."""
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
