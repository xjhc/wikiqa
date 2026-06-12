"""Hillclimbing tracker: one CSV row per eval run.

Columns are the headline named_metrics plus run provenance. Per-set breakdowns
live in the accompanying .summary.json — the tracker only holds the averages
needed to compare prompt versions at a glance.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

TRACKER_PATH = Path(__file__).resolve().parent.parent / "logs" / "tracker.csv"

COLUMNS = [
    "run_id",
    "prompt_id",
    "prompt_version",
    "search_section_hash",
    "suite_hash",
    "max_uses",
    "timestamp",
    "e2e_acc",
    "rq1_recall",
    "rq2_sim_acc",
    "memory_conflict_acc",
    "multi_hop_acc",
    "search_budget_exhausted",
    "avg_tool_calls",
    "log_file",
]


def next_run_id(path: Path = TRACKER_PATH) -> int:
    """Return max existing run_id + 1, or 1 if the tracker doesn't exist yet."""
    path = Path(path)
    if not path.exists():
        return 1
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        ids = [int(row["run_id"]) for row in reader if row.get("run_id", "").isdigit()]
    return max(ids) + 1 if ids else 1


def append_tracker(row: dict[str, Any], path: Path = TRACKER_PATH) -> None:
    """Write header if the file is new, then append one row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in COLUMNS})
