#!/usr/bin/env python3
"""One-off: closed-book burn over the full candidate pools (no tracker write).

Sonnet answers each candidate with no tools; Opus judges vs gold. A 'correct'
verdict means the fact is in parametric memory -> the question does not require
search (leaked). 'incorrect' means it requires search (keep). Confident-wrong
incorrects are disproved candidates (inspected separately from the answer text).
"""
import asyncio
from pathlib import Path

from wikiqa.data import load_jsonl_set
from wikiqa.evaluate import run_eval


async def burn(set_path: str, out: str) -> None:
    qs = load_jsonl_set(set_path, name=Path(set_path).stem)
    await run_eval(
        qs,
        conditions=("closed_book",),
        concurrency=8,
        out_path=Path(out),
        run_meta={"purpose": "candidate-burn", "sets_spec": set_path},
    )
    print(f"DONE {set_path} -> {out}")


async def main() -> None:
    await burn(
        "sets/candidates/post2026_samples.jsonl", "logs/burn_single.jsonl"
    )
    await burn(
        "sets/candidates/post2026_bridge_samples.jsonl", "logs/burn_bridge.jsonl"
    )
    print("ALL BURNS DONE")


if __name__ == "__main__":
    asyncio.run(main())
