#!/usr/bin/env python3
"""Semantic fixture-validity check (replaces the substring gold check).

For each simulated fixture, ask the judge: do these search snippets actually
support the gold answer to the question — attributable to the question's
subject, not a coincidental string match (a page number, an unrelated event,
a different person)? Rows judged unsupported are false-positive fixtures to
re-capture or quarantine.

Writes logs/fixture_validity.json: {qid: {supported, why}}.
"""
import asyncio
import json
from pathlib import Path

from anthropic import AsyncAnthropic

MODEL = "claude-opus-4-8"
SETS = ["post2026_single_hop", "post2026_multi_hop", "post2026_single_sim",
        "post2026_multi_sim", "disproved_facts"]

SYSTEM = """\
You verify eval fixtures. An assistant will answer a question using ONLY the \
Wikipedia search snippets shown — titles with short snippets. You are given the \
question, the gold (correct) answer, and those snippets.

Decide whether the snippets actually SUPPORT the gold answer: could a careful \
reader, using only these snippets, arrive at the gold answer and attribute it \
to the question's subject? Answer supported=false when the gold string appears \
only incidentally — as a page number, in an article about a different year or \
event, about a different person, or otherwise not stating the asked-for fact — \
even though the characters match. Answer supported=true when some snippet \
states or clearly implies the gold answer for THIS question. Judge support \
only, not whether the assistant would phrase it well.
"""

SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "supported": {"type": "boolean"},
            "why": {"type": "string"},
        },
        "required": ["supported", "why"],
        "additionalProperties": False,
    },
}


async def judge_one(client, sem, qid, question, gold, snippets):
    prompt = (f"Question: {question}\nGold answer: {gold}\n\n"
              f"Search snippets the assistant sees:\n{snippets}\n\n"
              "Do the snippets support the gold answer for this question?")
    async with sem:
        r = await client.messages.create(
            model=MODEL, max_tokens=4000, thinking={"type": "adaptive"},
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            output_config={"format": SCHEMA},
            messages=[{"role": "user", "content": prompt}],
        )
    text = next(b.text for b in r.content if b.type == "text")
    return qid, json.loads(text)


async def main():
    fix = json.loads(Path("sets/fixtures_sim.json").read_text())
    rows = {}
    for s in SETS:
        for row in (json.loads(l) for l in open(f"sets/{s}.jsonl") if l.strip()):
            rows[row["qid"]] = (row["question"], row["gold_answer"], row.get("eval_set", s))
    client = AsyncAnthropic(max_retries=5)
    sem = asyncio.Semaphore(8)
    tasks = [judge_one(client, sem, q, qn, g, fix.get(q, "")) for q, (qn, g, _) in rows.items()]
    out = {}
    for coro in asyncio.as_completed(tasks):
        qid, v = await coro
        out[qid] = v
        if not v["supported"]:
            print(f"UNSUPPORTED {qid}: {v['why'][:140]}", flush=True)
    Path("logs/fixture_validity.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    bad = [q for q, v in out.items() if not v["supported"]]
    print(f"\n{len(bad)}/{len(out)} fixtures judged UNSUPPORTED: {sorted(bad)}")


if __name__ == "__main__":
    asyncio.run(main())
