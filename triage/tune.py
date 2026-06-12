#!/usr/bin/env python3
"""Tune a retrieval query per non-leaked candidate and record live-reachability.

For each row, try a few candidate queries against the live Wikipedia API and
report, per query: does the source/hop article surface as a result-line title
('- Title:'), and does the gold answer appear in the snippet text. The first
query that gets gold into the snippet becomes the proposed snippet_query
(single) / capture_queries (bridge). Rows where nothing surfaces gold are
sim/quarantine candidates.

Writes logs/tune.json: {qid: {...}}.
"""
import asyncio
import json
from pathlib import Path

from wikiqa.wiki import WikiClient

# leaked (memory) -> pruned for a different reason; degenerate -> dropped.
SKIP = {
    # single LEAKED
    "post2026_007", "post2026_013", "post2026_018", "post2026_023", "post2026_034",
    # bridge LEAKED
    "bridge2026_005", "bridge2026_008", "bridge2026_011", "bridge2026_012",
    "bridge2026_020", "bridge2026_022", "bridge2026_023", "bridge2026_031",
    "bridge2026_040",
    # degenerate bridges
    "bridge2026_029", "bridge2026_030",
}


def title_hit(article: str, text: str) -> bool:
    return f"- {article}:".lower() in text.lower()


async def tune_single(w: WikiClient, r: dict) -> dict:
    art = r["source_article"]; gold = r["gold_answer"].lower()
    cands = [r["question"], art, f"{art} {r['gold_answer']}"]
    tried = []
    best = None
    for q in cands:
        res = await w.search(q)
        g = gold in res.lower(); t = title_hit(art, res)
        tried.append({"q": q, "gold_in_snip": g, "title_surfaced": t})
        if g and best is None:
            best = q
    return {"qid": r["qid"], "kind": "single", "gold": r["gold_answer"],
            "snippet_query": best, "reachable": best is not None, "tried": tried}


async def tune_bridge(w: WikiClient, r: dict) -> dict:
    h1 = r["hop1_article"]; h2 = r["hop2_article"]; ent = r["bridge_entity"]
    gold = r["gold_answer"].lower()
    # hop1 query should surface the bridge entity; hop2 should surface gold.
    res1 = await w.search(h1)
    ent_surf = ent.lower() in res1.lower() or title_hit(h2, res1)
    cands2 = [h2, ent, f"{ent} {r['gold_answer']}"]
    tried2 = []; best2 = None
    for q in cands2:
        res = await w.search(q)
        g = gold in res.lower()
        tried2.append({"q": q, "gold_in_snip": g})
        if g and best2 is None:
            best2 = q
    return {"qid": r["qid"], "kind": "bridge", "gold": r["gold_answer"],
            "hop1_surfaces_entity": ent_surf,
            "capture_queries": [h1, best2] if best2 else None,
            "reachable": (best2 is not None), "tried2": tried2}


async def main() -> None:
    single = [json.loads(l) for l in open("sets/candidates/post2026_samples.jsonl") if l.strip()]
    bridge = [json.loads(l) for l in open("sets/candidates/post2026_bridge_samples.jsonl") if l.strip()]
    w = WikiClient()
    out = {}
    try:
        for r in single:
            if r["qid"] in SKIP:
                continue
            res = await tune_single(w, r)
            out[r["qid"]] = res
            print(f"{'OK ' if res['reachable'] else 'SIM'} {r['qid']:16} q={res['snippet_query']!r}", flush=True)
        for r in bridge:
            if r["qid"] in SKIP:
                continue
            res = await tune_bridge(w, r)
            out[r["qid"]] = res
            tag = "OK " if res["reachable"] else "SIM"
            print(f"{tag} {r['qid']:16} ent_surf={res['hop1_surfaces_entity']} cap={res['capture_queries']}", flush=True)
    finally:
        await w.close()
    Path("logs/tune.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    n_ok = sum(v["reachable"] for v in out.values())
    print(f"\n{n_ok}/{len(out)} reachable; logs/tune.json written")


if __name__ == "__main__":
    asyncio.run(main())
