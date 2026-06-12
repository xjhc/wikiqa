"""LLM judge: binary verdict on a free-text answer vs. the gold answer."""

from __future__ import annotations

import json
from typing import Any

from anthropic import AsyncAnthropic

JUDGE_MODEL = "claude-opus-4-8"
# The judge prompt is versioned by hash in run metadata (see
# evaluate.build_run_meta); verdicts are not comparable across judge
# versions — re-judge stored transcripts instead.

JUDGE_SYSTEM = """\
You are the grader in an automated evaluation of a question-answering \
assistant. The assistant was asked a factual question; depending on the \
configuration under test, it answered either from Wikipedia search results \
or from its own knowledge. You will see the question, a gold reference \
answer, and the assistant's reply.

Decide whether the reply answers the question correctly — that is, whether \
it conveys the same fact(s) as the gold answer. Ignore differences in \
phrasing, capitalization, abbreviation, quoted citations, and extra detail, \
as long as the asked-for fact matches ("FDR" matches "Franklin D. \
Roosevelt"). The reply is incorrect if it gives a different fact, answers \
only part of a multi-part question, gives no answer, declines, or mainly \
reports tool problems. Judge factual agreement only — not style, length, or \
citation formatting.
"""

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["correct", "incorrect"]},
        },
        "required": ["verdict"],
        "additionalProperties": False,
    },
}


async def grade(
    client: AsyncAnthropic, question: str, gold: str, model_answer: str
) -> dict[str, str]:
    prompt = (
        f"Question: {question}\n"
        f"Gold answer: {gold}\n"
        f"Assistant's reply: {model_answer}\n\n"
        "Is the reply correct?"
    )
    response = await client.messages.create(
        model=JUDGE_MODEL,
        # Headroom for adaptive thinking, which counts toward max_tokens; the
        # schema keeps the visible output to a few tokens regardless.
        max_tokens=8000,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": JUDGE_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        output_config={"format": VERDICT_SCHEMA},
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
