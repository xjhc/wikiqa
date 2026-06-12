#!/usr/bin/env python3
"""Repair fixtures whose captured snippet is missing the gold answer.

Wikipedia search has result-count instability (see wiki.py): a query that
surfaced gold during tuning can miss it on the capture draw. Fixtures are
frozen once written, so each must *contain* gold. For every set qid whose
current fixture lacks gold, recapture by concatenating the row's primary
query with a gold-bearing fallback, retrying through the flakiness.
"""
import asyncio
import json
from pathlib import Path

from wikiqa.wiki import WikiClient

SETS = ["post2026_single_hop", "post2026_multi_hop", "post2026_single_sim",
        "post2026_multi_sim", "disproved_facts"]
FIX = "sets/fixtures_sim.json"
RETRIES = 4


def queries_for(r):
    """primary queries already on the row, plus a gold-bearing fallback."""
    g = r["gold_answer"]
    qs = []
    if "snippet_query" in r:
        qs.append(r["snippet_query"])
    if "capture_queries" in r:
        qs += r["capture_queries"]
    if r.get("hop1_article") and r.get("hop2_article"):
        qs += [r["hop1_article"], r["hop2_article"]]
    if r.get("source_article"):
        qs.append(f"{r['source_article']} {g}")
    if r.get("bridge_entity"):
        qs.append(f"{r['bridge_entity']} {g}")
    elif r.get("hop2_article"):
        qs.append(f"{r['hop2_article']} {g}")
    elif r.get("source_article"):
        qs.append(f"{r['source_article']} {g}")
    # dedupe, keep order
    seen, out = set(), []
    for q in qs:
        if q not in seen:
            seen.add(q); out.append(q)
    return out


async def main():
    fix = json.loads(Path(FIX).read_text())
    rows = {}
    for s in SETS:
        for r in (json.loads(l) for l in open(f"sets/{s}.jsonl") if l.strip()):
            rows[r["qid"]] = r
    bad = [q for q, r in rows.items()
           if r["gold_answer"].lower() not in fix.get(q, "").lower()]
    print("missing gold in fixture:", bad or "none")
    if not bad:
        return
    w = WikiClient()
    try:
        for qid in bad:
            r = rows[qid]; g = r["gold_answer"].lower()
            qs = queries_for(r)
            captured = None
            for attempt in range(RETRIES):
                texts = []
                for q in qs:
                    texts.append(await w.search(q))
                combined = "\n".join(texts)
                if g in combined.lower():
                    captured = combined
                    break
            if captured:
                fix[qid] = captured
                print(f"FIXED {qid} (attempt within {RETRIES}, {len(qs)} queries)")
            else:
                print(f"STILL MISSING {qid} -- consider quarantine")
    finally:
        await w.close()
    Path(FIX).write_text(json.dumps(fix, indent=2, ensure_ascii=False) + "\n")
    print("fixtures_sim.json updated")


if __name__ == "__main__":
    asyncio.run(main())
