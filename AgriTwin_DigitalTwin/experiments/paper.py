"""Regenerate Phase 9 metrics and Phase 10 figures from the active source."""
from datetime import datetime

import config
from .held_out import collect
from .metrics import build_report


def main():
    root = (config.RESULTS / "reports").resolve()
    if root.is_relative_to((config.ROOT / "results" / "legacy").resolve()):
        raise ValueError("Refusing to write a report inside results/legacy")
    out = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    tables, meta = collect()
    build_report(out, tables, meta)
