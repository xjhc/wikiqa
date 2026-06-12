#!/usr/bin/env python3
"""Recover or condemn fixtures the validity judge marked unsupported.

For each unsupported qid, cast a wider net: issue several targeted queries
aimed at the MISSING fact (the bridging result, the current count), concatenate
the snippets, and re-judge. If now supported, update the fixture and record the
working capture_queries. If still unsupported, mark for quarantine — the answer
is not reachable through the snippet channel.

Writes logs/recapture.json: {qid: {status: fixed|quarantine, queries, why}}.
"""
import asyncio
import json
from pathlib import Path

from anthropic import AsyncAnthropic
from wikiqa.wiki import WikiClient
from triage.judge_fixtures import SYSTEM, SCHEMA, MODEL  # reuse the validity judge

SETS = ["post2026_single_hop", "post2026_multi_hop", "post2026_single_sim",
        "post2026_multi_sim", "disproved_facts"]


def candidate_queries(r):
    g = r["gold_answer"]
    ev = r.get("hop1_article") or r.get("source_article") or ""
    ent = r.get("bridge_entity") or r.get("hop2_article") or r.get("source_article") or ""
    qs = [
        f"{ev} {g}",
        f"{ent} {g}",
        f"{ev} {ent}",
        f"{ev} result winner",
        r["question"],
        ent,
        ev,
    ]
    seen, out = set(), []
    for q in qs:
        q = q.strip()
        if q and q not in seen:
            seen.add(q); out.append(q)
    return out


async def judge(client, sem, question, gold, snippets):
    prompt = (f"Question: {question}\nGold answer: {gold}\n\n"
              f"Search snippets the assistant sees:\n{snippets}\n\n"
              "Do the snippets support the gold answer for this question?")
    async with sem:
        resp = await client.messages.create(
            model=MODEL, max_tokens=4000, thinking={"type": "adaptive"},
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            output_config={"format": SCHEMA},
            messages=[{"role": "user", "content": prompt}],
        )
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


async def main():
    bad = sorted(k for k, v in json.load(open("logs/fixture_validity.json")).items()
                 if not v["supported"])
    rows = {}
    for s in SETS:
        for r in (json.loads(l) for l in open(f"sets/{s}.jsonl") if l.strip()):
            rows[r["qid"]] = r
    fix = json.loads(Path("sets/fixtures_sim.json").read_text())
    client = AsyncAnthropic(max_retries=5)
    sem = asyncio.Semaphore(6)
    w = WikiClient()
    out = {}
    try:
        for qid in bad:
            r = rows[qid]
            qs = candidate_queries(r)
            texts = [await w.search(q) for q in qs]
            combined = "\n".join(texts)
            v = await judge(client, sem, r["question"], r["gold_answer"], combined)
            if v["supported"]:
                fix[qid] = combined
                out[qid] = {"status": "fixed", "queries": qs, "why": v["why"][:160]}
                print(f"FIXED       {qid}", flush=True)
            else:
                out[qid] = {"status": "quarantine", "queries": qs, "why": v["why"][:160]}
                print(f"QUARANTINE  {qid}: {v['why'][:120]}", flush=True)
    finally:
        await w.close()
    Path("sets/fixtures_sim.json").write_text(json.dumps(fix, indent=2, ensure_ascii=False) + "\n")
    Path("logs/recapture.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    nf = sum(1 for v in out.values() if v["status"] == "fixed")
    print(f"\nfixed {nf}, quarantine {len(out)-nf}; fixtures updated for fixed ones")


if __name__ == "__main__":
    asyncio.run(main())
