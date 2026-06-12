"""Simulated retrieval: serve frozen, evidence-bearing search results.

The RQ2 instrument (see README → Evals). A FixtureWikiClient returns one
canned search result — captured from the live API via queries verified at
authoring time — for *every* search the agent makes. Retrieval is thereby
held perfect and frozen: any failure on a simulated run is a use-of-evidence
failure, and reruns are immune to Wikipedia drift.

This is a test double in the eval, not a harness change: the agent loop is
untouched and receives the fixture through the same ``wiki`` parameter.

Build fixtures once per eval set (live API; see build_fixtures for how the
queries are chosen per row):

    python -m wikiqa.fixture sets/post2026_single_hop.jsonl sets/fixtures_sim.json --merge

Then run the simulated condition:

    python run_eval.py --sets post2026_single:all --conditions simulated \
        --fixtures sets/fixtures_sim.json
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from .wiki import WikiClient


class FixtureWikiClient:
    """Drop-in for WikiClient that answers every search with one canned result."""

    def __init__(self, canned: str) -> None:
        self._canned = canned

    async def search(self, query: str, limit: int = 8) -> str:
        return self._canned

    async def close(self) -> None:
        pass


def load_fixtures(path: str | Path) -> dict[str, str]:
    """qid -> canned search-result text."""
    return json.loads(Path(path).read_text())


async def build_fixtures(
    set_path: str | Path, out_path: str | Path, merge: bool = False
) -> None:
    """Capture evidence-bearing search results per question.

    Query source priority per row:
      1. ``snippet_query``  — single verified query (single-hop sets)
      2. ``capture_queries`` — explicit list of queries (multi_sim sets)
      3. ``hop1_article`` + ``hop2_article`` — inferred for bridge sets

    For multi-query rows, results are concatenated so the fixture contains
    evidence from all articles. With ``merge=True``, existing entries in
    out_path are preserved and only new qids are added.
    """
    rows = [
        json.loads(line)
        for line in Path(set_path).read_text().splitlines()
        if line.strip()
    ]
    wiki = WikiClient()
    new_fixtures: dict[str, str] = {}
    try:
        for r in rows:
            if "snippet_query" in r:
                queries = [r["snippet_query"]]
            elif "capture_queries" in r:
                queries = r["capture_queries"]
            elif "hop1_article" in r and "hop2_article" in r:
                queries = [r["hop1_article"], r["hop2_article"]]
            else:
                raise ValueError(
                    f"{r['qid']}: no query source — need snippet_query, "
                    "capture_queries, or hop1_article+hop2_article"
                )
            results = [await wiki.search(q) for q in queries]
            combined = "\n".join(results)
            new_fixtures[r["qid"]] = combined
            ok = r["gold_answer"].lower() in combined.lower()
            print(f"{'ok  ' if ok else 'WARN gold missing'} {r['qid']}")
    finally:
        await wiki.close()

    if merge and Path(out_path).exists():
        existing = json.loads(Path(out_path).read_text())
        existing.update(new_fixtures)
        fixtures = existing
    else:
        fixtures = new_fixtures

    Path(out_path).write_text(json.dumps(fixtures, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(fixtures)} total fixtures written to {out_path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Build or extend fixture files for the simulated eval condition."
    )
    ap.add_argument("set_path", help="JSONL eval set to build fixtures for")
    ap.add_argument("out_path", help="JSON fixture file to write (or extend)")
    ap.add_argument(
        "--merge",
        action="store_true",
        help="merge new fixtures into an existing file instead of overwriting",
    )
    a = ap.parse_args()
    asyncio.run(build_fixtures(a.set_path, a.out_path, merge=a.merge))
