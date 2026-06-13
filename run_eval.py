#!/usr/bin/env python3
"""Run the WikiQA eval.

Two primary conditions:
    tools        — search ENABLED: agent loop with search_wikipedia (max_uses cap)
    simulated    — search PERFECT: every query returns the frozen evidence fixture

Eval sets (--sets): comma-separated specs of the form name_or_path[:count].
A name is a registered set (see EVAL_SETS in wikiqa/data.py); a path is a
custom .jsonl set. Count defaults to -n; ":all" takes the entire set.
The default is the full suite (60 runs over 44 dev questions, each stratum under its condition).

Examples:
    python run_eval.py                                  # default suite, all strata
    python run_eval.py --sets post2026_single:all --conditions tools
    python run_eval.py --sets post2026_multi:all --conditions simulated --fixtures sets/fixtures_sim.json
    python run_eval.py --ask "Who wrote Dune?"          # one-off, search enabled
    python run_eval.py --ask "Who wrote Dune?" --closed-book   # one-off, no search
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from wikiqa.agent import PROMPT_ID, SEARCH_SECTION_VERSION
from wikiqa.data import (
    DEFAULT_FIXTURES,
    DEFAULT_SUITE_PLAN,
    load_eval_sets,
    parse_set_specs,
)
from wikiqa.evaluate import run_eval
from wikiqa.tracker import TRACKER_PATH, append_tracker, next_run_id


def main() -> None:
    run_id = next_run_id()

    p = argparse.ArgumentParser()
    p.add_argument(
        "--sets",
        default=None,
        help="comma-separated eval-set specs: name_or_path[:count|:all]. "
        "Omit (with --conditions also omitted) to run the default suite.",
    )
    p.add_argument(
        "-n",
        type=int,
        default=20,
        help="default question count for sets without an explicit :count",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--conditions",
        default=None,
        help="comma-separated: tools, closed_book, simulated (needs --fixtures). "
        "Applied to every set; default with --sets given is tools,closed_book",
    )
    p.add_argument(
        "--fixtures",
        default=None,
        help="fixtures JSON for the simulated condition (build with python -m wikiqa.fixture)",
    )
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument(
        "--max-uses", type=int, default=4, help="search calls allowed per question"
    )
    p.add_argument("--out", default=f"logs/run_{run_id:03d}.jsonl")
    p.add_argument(
        "--no-tracker",
        action="store_true",
        help="don't append a row to the tracker (for ablations / seed studies)",
    )
    p.add_argument("--ask", default=None, help="ask a single question and exit")
    p.add_argument(
        "--closed-book",
        action="store_true",
        help="with --ask: disable search (closed-book probe)",
    )
    args = p.parse_args()

    if args.ask:
        asyncio.run(_ask(args.ask, args.max_uses, args.closed_book))
        return

    suite_mode = args.sets is None and args.conditions is None
    fixtures = None
    if args.fixtures:
        from wikiqa.fixture import load_fixtures

        fixtures = load_fixtures(args.fixtures)

    if suite_mode:
        # Default suite: each stratum runs under its designated condition.
        plan = []
        for spec, cond in DEFAULT_SUITE_PLAN:
            for q in load_eval_sets(parse_set_specs(spec), seed=args.seed):
                plan.append((q, cond))
        if fixtures is None:
            from wikiqa.fixture import load_fixtures

            fixtures = load_fixtures(DEFAULT_FIXTURES)
        questions, conditions = [], ()
        sets_spec = "default-suite"
    else:
        sets_spec = args.sets or ",".join(s for s, _ in DEFAULT_SUITE_PLAN)
        questions = load_eval_sets(
            parse_set_specs(sets_spec), default_n=args.n, seed=args.seed
        )
        conditions = tuple(
            c.strip() for c in (args.conditions or "tools,closed_book").split(",")
        )
        plan = None

    out_path = Path(args.out)
    result = asyncio.run(
        run_eval(
            questions,
            conditions=conditions,
            concurrency=args.concurrency,
            max_uses=args.max_uses,
            out_path=out_path,
            run_meta={"seed": args.seed, "sets_spec": sets_spec},
            fixtures=fixtures,
            plan=plan,
        )
    )

    nm = result.get("named_metrics", {})
    print("\n=== named metrics ===")
    print(f"  e2e_acc:             {nm.get('e2e_acc')}")
    print(f"  rq1_recall:          {nm.get('rq1_recall')}")
    print(f"  rq2_sim_acc:         {nm.get('rq2_sim_acc')}")
    print(f"  memory_conflict_acc: {nm.get('memory_conflict_acc')}")
    print(f"  multi_hop_acc:       {nm.get('multi_hop_acc')}")
    print(f"  search_budget_exhausted: {nm.get('search_budget_exhausted')}")
    print(f"  avg_tool_calls:      {nm.get('avg_tool_calls')}")
    print()

    print(json.dumps(result, indent=2))
    print(f"\nPer-question records written to {args.out}")
    print(f"Summary + run metadata written to {out_path.with_suffix('.summary.json')}")

    if args.no_tracker:
        print("(--no-tracker: skipping tracker append)")
        return

    meta = result.get("meta", {})
    append_tracker(
        {
            "run_id": run_id,
            "prompt_id": PROMPT_ID,
            "prompt_version": SEARCH_SECTION_VERSION,
            "search_section_hash": meta.get("search_section_hash", ""),
            "suite_hash": meta.get("suite_hash", ""),
            "max_uses": args.max_uses,
            "timestamp": meta.get("timestamp", ""),
            **{k: nm.get(k, "") for k in (
                "e2e_acc", "rq1_recall", "rq2_sim_acc",
                "memory_conflict_acc", "multi_hop_acc",
                "search_budget_exhausted", "avg_tool_calls",
            )},
            "log_file": args.out,
        },
        path=TRACKER_PATH,
    )
    print(f"Tracker row appended to {TRACKER_PATH}")


async def _ask(question: str, max_uses: int, closed_book: bool = False) -> None:
    from anthropic import AsyncAnthropic

    from wikiqa.agent import answer_closed_book, answer_with_tools
    from wikiqa.wiki import WikiClient

    client = AsyncAnthropic()
    if closed_book:
        res = await answer_closed_book(client, question)
    else:
        wiki = WikiClient()
        try:
            res = await answer_with_tools(client, wiki, question, max_uses=max_uses)
        finally:
            await wiki.close()
    print("=== transcript ===")
    for m in res.transcript:
        if isinstance(m["content"], str):
            print(f"[{m['role']}] {m['content']}")
            continue
        for b in m["content"]:
            t = b.get("type")
            if t == "text":
                print(f"[{m['role']}: text] {b['text']}")
            elif t == "thinking":
                print(f"[{m['role']}: thinking] {b.get('thinking', '')[:300]}")
            elif t == "tool_use":
                print(f"[{m['role']}: tool_use] {b['name']}({json.dumps(b['input'])})")
            elif t == "tool_result":
                preview = str(b.get("content", ""))[:200].replace("\n", " ")
                print(f"[{m['role']}: tool_result] {preview}")
    print("\n=== answer ===")
    print(res.answer)
    print(
        f"\n[stop: {res.stop_path}, {res.tool_calls} tool calls, "
        f"{res.api_calls} API calls, {res.input_tokens} in / "
        f"{res.output_tokens} out tokens ({res.cache_read_tokens} cached), "
        f"{res.latency_s:.1f}s]"
    )


if __name__ == "__main__":
    main()
