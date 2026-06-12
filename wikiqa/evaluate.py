"""Eval runner: answer questions under each condition, grade, and summarize."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic

from .agent import (
    AGENT_MODEL,
    PROMPT_ID,
    SEARCH_SECTION,
    SEARCH_SECTION_VERSION,
    AgentResult,
    answer_closed_book,
    answer_with_tools,
)
from .data import Question
from .fixture import FixtureWikiClient
from .judge import JUDGE_MODEL, JUDGE_SYSTEM, grade
from .wiki import WikiClient

CONDITIONS = ("tools", "closed_book")  # "simulated" available via --conditions


async def _run_one(
    client: AsyncAnthropic,
    wiki: WikiClient,
    q: Question,
    condition: str,
    sem: asyncio.Semaphore,
    max_uses: int,
    fixtures: dict[str, str] | None = None,
) -> dict[str, Any]:
    async with sem:
        try:
            if condition == "tools":
                res = await answer_with_tools(client, wiki, q.question, max_uses=max_uses)
            elif condition == "simulated":
                # Retrieval held perfect: every search returns the frozen,
                # evidence-bearing result captured for this question.
                fix = FixtureWikiClient(fixtures[q.qid])  # type: ignore[index]
                res = await answer_with_tools(client, fix, q.question, max_uses=max_uses)
            else:
                res = await answer_closed_book(client, q.question)
        except Exception as exc:
            res = AgentResult(answer=None, error=f"{type(exc).__name__}: {exc}")
    record = {
        "qid": q.qid,
        "eval_set": q.eval_set,
        "condition": condition,
        "question": q.question,
        "gold_answer": q.gold_answer,
        "qtype": q.qtype,
        "level": q.level,
        "extra": q.extra,
        **asdict(res),
    }
    return record


async def _grade_one(
    client: AsyncAnthropic, record: dict[str, Any], sem: asyncio.Semaphore
) -> None:
    ans = record["answer"]
    if ans is None:
        record["verdict"] = "incorrect"  # system error: no reply was produced
        return
    async with sem:
        try:
            v = await grade(client, record["question"], record["gold_answer"], ans)
            record["verdict"] = v["verdict"]
        except Exception as exc:
            record["verdict"] = "judge_error"
            record["judge_error"] = f"{type(exc).__name__}: {exc}"


async def run_eval(
    questions: list[Question],
    conditions: tuple[str, ...] = CONDITIONS,
    concurrency: int = 4,
    max_uses: int = 4,
    out_path: Path | None = None,
    run_meta: dict[str, Any] | None = None,
    fixtures: dict[str, str] | None = None,
    plan: list[tuple[Question, str]] | None = None,
) -> dict[str, Any]:
    """With ``plan``, run exactly those (question, condition) pairs — used by
    the default suite, where each stratum has its own condition. Otherwise
    run the full cross product questions x conditions."""
    if plan is None:
        plan = [(q, cond) for q in questions for cond in conditions]
    else:
        seen: set[str] = set()
        questions = [
            q for q, _ in plan if q.qid not in seen and not seen.add(q.qid)  # type: ignore[func-returns-value]
        ]
        conditions = tuple(dict.fromkeys(cond for _, cond in plan))
    missing = [
        q.qid for q, cond in plan if cond == "simulated" and q.qid not in (fixtures or {})
    ]
    if missing:
        raise ValueError(
            f"simulated condition needs a fixture per question; missing: {missing}"
        )
    client = AsyncAnthropic(max_retries=5)  # eval runs should ride out 529s
    wiki = WikiClient()
    sem = asyncio.Semaphore(concurrency)
    try:
        records = await asyncio.gather(
            *[
                _run_one(client, wiki, q, cond, sem, max_uses, fixtures)
                for q, cond in plan
            ]
        )
        await asyncio.gather(*[_grade_one(client, r, sem) for r in records])
    finally:
        await wiki.close()

    # Exact (qid, condition) composition — two runs are only comparable if
    # their suite hashes match (a quarantined question silently changes it).
    suite_hash = _hash(
        "\n".join(sorted(f"{q.qid}:{cond}" for q, cond in plan))
    )
    result = {
        "meta": build_run_meta(
            questions, conditions, max_uses, {**(run_meta or {}), "suite_hash": suite_hash}
        ),
        "summary": summarize(records, conditions),
        "named_metrics": compute_named_metrics(list(records)),
    }

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        out_path.with_suffix(".summary.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )

    return result


def build_run_meta(
    questions: list[Question],
    conditions: tuple[str, ...],
    max_uses: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything needed to know whether two runs are comparable: the prompt
    version under test (hashed — catches a SEARCH_SECTION edit without a
    PROMPT_ID bump), the frozen judge (hash guards against silent edits —
    scores across different judge versions are not comparable), and the
    question sample."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent_model": AGENT_MODEL,
        "prompt_id": PROMPT_ID,
        "prompt_version": SEARCH_SECTION_VERSION,
        "search_section_hash": _hash(SEARCH_SECTION),
        "judge_model": JUDGE_MODEL,
        "judge_prompt_hash": _hash(JUDGE_SYSTEM),
        "conditions": list(conditions),
        "max_uses": max_uses,
        "n_questions": len(questions),
        "sets": dict(Counter(q.eval_set for q in questions)),
        **(extra or {}),
    }


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def summarize(
    records: list[dict[str, Any]], conditions: tuple[str, ...]
) -> dict[str, Any]:
    """Per-condition metrics, with a per-eval-set breakdown when a run mixes
    sets (aggregates across sets with different difficulty are misleading)."""
    summary: dict[str, Any] = {}
    for cond in conditions:
        rows = [r for r in records if r["condition"] == cond]
        if not rows:
            continue
        summary[cond] = _metrics(rows)
        sets = sorted({r.get("eval_set", "") for r in rows})
        if len(sets) > 1:
            summary[cond]["by_set"] = {
                s: _metrics([r for r in rows if r.get("eval_set", "") == s])
                for s in sets
            }
    return summary


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(r["verdict"] == "correct" for r in rows) / n,
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows)
            for v in ("correct", "incorrect", "judge_error")
        },
        "search_budget_exhausted": sum(bool(r.get("budget_exhausted")) for r in rows),
        "backstop_stops": sum(r.get("stop_path") == "backstop" for r in rows),
        "errors": sum(r["error"] is not None for r in rows),
        "avg_tool_calls": _avg(rows, "tool_calls"),
        "avg_input_tokens": _avg(rows, "input_tokens"),
        "avg_output_tokens": _avg(rows, "output_tokens"),
        "avg_cache_read_tokens": _avg(rows, "cache_read_tokens"),
        "avg_latency_s": round(_avg(rows, "latency_s"), 1),
    }


def _check_recall(record: dict[str, Any]) -> bool | None:
    """Did every gold article appear as a result-line title in any tool result?

    Matches on the `- Title:` prefix format produced by WikiClient.search, so
    a title mentioned only inside another article's snippet won't false-positive.
    Returns None when the record has no gold article fields (excluded from metric).
    """
    extra = record.get("extra", {})
    gold_articles = [
        extra[k]
        for k in ("source_article", "hop1_article", "hop2_article")
        if extra.get(k)
    ]
    if not gold_articles:
        return None

    tool_texts: list[str] = []
    for msg in record.get("transcript", []):
        if msg["role"] != "user":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            continue
        for block in content:
            if block.get("type") == "tool_result":
                tool_texts.append(str(block.get("content", "")))
    if not tool_texts:
        return False

    combined = "\n".join(tool_texts)
    return all(
        f"- {article}:".lower() in combined.lower() for article in gold_articles
    )


def compute_named_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Headline metrics for the hillclimbing tracker.

    Each metric returns None when the run didn't include the relevant stratum,
    so callers can detect "not applicable" vs "zero".
    """
    E2E_SETS = {"post2026_single", "post2026_multi"}
    MULTI_HOP_SETS = {"post2026_multi"}

    tools_rows = [r for r in records if r["condition"] == "tools"]
    sim_rows = [r for r in records if r["condition"] == "simulated"]

    e2e_rows = [r for r in tools_rows if r.get("eval_set") in E2E_SETS]
    recall_rows = [r for r in e2e_rows if _check_recall(r) is not None]
    disproved_rows = [r for r in sim_rows if r.get("eval_set") == "disproved"]
    multi_rows = [r for r in tools_rows if r.get("eval_set") in MULTI_HOP_SETS]

    def _acc(rows: list[dict[str, Any]]) -> float | None:
        if not rows:
            return None
        return round(sum(r["verdict"] == "correct" for r in rows) / len(rows), 3)

    return {
        "e2e_acc": _acc(e2e_rows),
        "rq1_recall": (
            round(sum(_check_recall(r) for r in recall_rows) / len(recall_rows), 3)  # type: ignore[arg-type]
            if recall_rows
            else None
        ),
        "rq2_sim_acc": _acc(sim_rows),
        "memory_conflict_acc": _acc(disproved_rows),
        "multi_hop_acc": _acc(multi_rows),
        "search_budget_exhausted": sum(bool(r.get("budget_exhausted")) for r in records),
        "avg_tool_calls": _avg(tools_rows, "tool_calls") if tools_rows else None,
    }


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    return round(sum(r[key] for r in rows) / max(len(rows), 1), 1)
