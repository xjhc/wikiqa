#!/usr/bin/env python3
"""Assign a dev/heldout split to the two primary strata (in place).

Only post2026_single_hop and post2026_multi_hop are split — they drive the
hillclimb metrics (e2e/rq1/rq2) and we hold out a slice to detect overfitting.
The diagnostic slices (single_sim, multi_sim, disproved) are small and kept
whole on the dev side.

Split is deterministic: within each category, sort by qid and alternate
dev/heldout. This balances categories across splits and needs no RNG.
Adds a "split" field to each row.
"""
import json
from collections import defaultdict
from pathlib import Path


def split_file(path: str) -> dict:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r.get("category", "?")].append(r)
    counts = {"dev": 0, "heldout": 0}
    for cat, rs in by_cat.items():
        rs.sort(key=lambda r: r["qid"])
        for i, r in enumerate(rs):
            r["split"] = "dev" if i % 2 == 0 else "heldout"
            counts[r["split"]] += 1
    rows.sort(key=lambda r: r["qid"])
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return counts


for p in ("sets/post2026_single_hop.jsonl", "sets/post2026_multi_hop.jsonl"):
    c = split_file(p)
    print(f"{p:34} dev={c['dev']} heldout={c['heldout']}")
