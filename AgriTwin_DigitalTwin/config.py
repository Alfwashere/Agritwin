"""Workbook settings. Relative paths start at the project directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "dataset" / "AgriTwin_Sample_Dataset.xlsx"
DATA_PATH = ROOT / os.getenv("AGRITWIN_DATASET", str(SAMPLE))
SOURCE = os.getenv("AGRITWIN_SOURCE", "sample")
COLUMN_MAP = {}  # incoming header -> canonical field
UNITS = {}  # canonical field -> declared unit when absent from Data_Dictionary


def output_dirs(source):
    if source not in ("sample", "real"):
        raise ValueError("Source must be sample or real")
    return ROOT / "results" / source, ROOT / "models" / source


RESULTS, MODELS = output_dirs(SOURCE)
DATABASE_PATH = ROOT / "database" / f"agritwin_{SOURCE}.db"

# Optional institution-supplied inclusive (lower, upper) bounds by soil
# feature name in workbook units. Used only for descriptive warnings.
SOIL_REFERENCE_RANGES = {}

# Phase 9 protocol, fixed before computing held-out sensitivity.
# Positions are empirical quantiles of each outer fold's training rows only.
SWEEP_QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
NPK_QUANTILE = 0.75
ELEVATED_SPAN = 0.10  # extrapolation beyond the fold maximum, reported separately
SENSITIVITY_IRRIGATION_MM = 10.0
SENSITIVITY_SEED = 42
RELIABILITY_BINS = 10
