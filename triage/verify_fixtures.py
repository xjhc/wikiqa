#!/usr/bin/env python3
"""Article-scoped fixture verifier (offline).

The original gold check was `gold in concatenated_results` — a plain substring
match that admits false positives (gold appears in some unrelated result line).
This check is stricter: the gold must appear in the snippet of the row's TARGET
article — source_article (single) or hop2_article (bridge) — i.e. attributable
to the article that actually answers the question.

Reports, per row: old (anywhere) vs new (in target snippet). Rows that pass old
but fail new are false-positive fixtures to re-capture or quarantine.
"""
import json
from pathlib import Path

SETS = ["post2026_single_hop", "post2026_multi_hop", "post2026_single_sim",
        "post2026_multi_sim", "disproved_facts"]


def parse(fixture_text):
    """-> list of (title, snippet) from '- Title: snippet' lines."""
    out = []
    for line in fixture_text.splitlines():
        line = line.strip()
        if line.startswith("- ") and ": " in line:
            title, snip = line[2:].split(": ", 1)
            out.append((title.strip(), snip))
    return out


def target_article(row):
    return row.get("hop2_article") or row.get("source_article")


def main():
    fix = json.loads(Path("sets/fixtures_sim.json").read_text())
    flagged = []
    for s in SETS:
        for row in (json.loads(l) for l in open(f"sets/{s}.jsonl") if l.strip()):
            qid = row["qid"]; gold = row["gold_answer"].lower()
            text = fix.get(qid, "")
            old = gold in text.lower()
            tgt = target_article(row)
            results = parse(text)
            tgt_snips = [snip for (t, snip) in results if tgt and t.lower() == tgt.lower()]
            new = any(gold in snip.lower() for snip in tgt_snips)
            # also: does gold appear in ANY result whose title looks on-topic?
            if old and not new:
                # where did the substring actually match?
                where = [t for (t, snip) in results if gold in snip.lower()] or \
                        (["<title-or-join>"] if gold in text.lower() else [])
                flagged.append((s, qid, row["gold_answer"], tgt, where, bool(tgt_snips)))
    print(f"{'set':22} {'qid':18} gold            target_article / where-matched")
    for s, qid, gold, tgt, where, tgt_present in flagged:
        note = "" if tgt_present else "  [target article not in fixture!]"
        print(f"FALSE-POS {s:14} {qid:18} {gold[:14]:14} tgt={tgt!r} matched_in={where}{note}")
    print(f"\n{len(flagged)} false-positive fixtures (pass substring, fail article-scoped)")


if __name__ == "__main__":
    main()
