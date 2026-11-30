"""Shared settings for the Global Stress Index project.

Every module imports its numbers from here so the whole team uses the same
window, split, seeds and scenario settings. Change a value here, not inside
a module, and tell the team (it changes everyone's results).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# EOW_DATA_DIR lets the tests run on a temporary folder without touching your data.
DATA_DIR = Path(os.environ.get("EOW_DATA_DIR", ROOT / "data"))
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
OUTPUTS = Path(os.environ.get("EOW_OUTPUT_DIR", ROOT / "outputs"))

# Study window (inclusive). 2025 is a partial year in EM-DAT and OWID.
YEAR_START = 1959
YEAR_END = 2024

# Time-based split: train on YEAR_START..TRAIN_END, test on TRAIN_END+1..YEAR_END.
TRAIN_END = 2015

SEED = 42
RF_TREES = 300
RF_LAGS = (1, 2)

# K-means / label spreading
KMEANS_K = 3                      # calm, stressed, crisis
KMEANS_K_RANGE = range(2, 7)      # for the elbow / silhouette table
SEED_FRACTION = 0.20              # share of most typical years per period kept as known labels
LABEL_SPREADING = dict(kernel="knn", n_neighbors=5, alpha=0.2, max_iter=1000)
PERIOD_NAMES = ["calm", "stressed", "crisis"]

# Scenarios: each indicator is extended with the linear trend of its last
# TREND_WINDOW years. Climate slopes are multiplied by the scenario value.
HORIZON_END = 2100
TREND_WINDOW = 20
SCENARIOS = {"optimistic": 0.5, "baseline": 1.0, "pessimistic": 1.5}

# The four domains that make up the index, in a fixed order.
DOMAINS = ["climate", "mortality", "disasters", "pandemic"]

# Who owns each domain. The integrator's domains are final once their module runs;
# the others are provisional until that member's submission is installed with
# python -m tools.adopt install/convert.
DOMAIN_OWNERS = {"climate": "Climate member", "mortality": "Birth and death rate member",
                 "disasters": "Integrator", "pandemic": "Integrator"}
INTEGRATOR_DOMAINS = ("disasters", "pandemic")

# If your OWID disaster file has several death columns, name the right one here.
OWID_DISASTER_COLUMN = None


def is_stub() -> bool:
    """True when data/raw holds synthetic stub data (made by make_stub_data.py)."""
    return (RAW / "_IS_STUB.txt").exists()
