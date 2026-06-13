"""The question-answering agent: a standard tool-use loop over Wikipedia search.

Loop semantics follow the standard convention: while the model returns tool
calls, execute them; a response with no tool calls is the final answer to the
user. Structure (answered/declined, citations) is recovered by the judge at
eval time, not imposed on the agent.

Harness parameters:
- ``max_uses`` (default 4): cap on search_wikipedia calls per question.
  Enforced the same way as the server-side web_search tool's ``max_uses`` —
  calls beyond the cap return an error tool result and the model answers with
  the evidence it has. The cap is also stated in the tool description so the
  model can budget. We track whether the model used its entire budget
  (``budget_exhausted``: searches_used reached max_uses) — a meaningful "did
  it need all its searches" signal, unlike an over-cap flag, which never fires
  because the model obeys the stated cap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from anthropic import AsyncAnthropic

from .wiki import WikiClient

AGENT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_USES = 4
MAX_TURNS = 12  # backstop only; should never bind with max_uses enforcement

# Stand-in for the large production system prompt. Frozen — never edited
# during search-section experiments.
PREAMBLE = """\
You are Claude, a helpful AI assistant. You assist users with questions and \
tasks, responding accurately and concisely. You are direct and factual, and \
you acknowledge uncertainty rather than guessing.
"""

# The section we own and iterate on. Version every change.
# Prompt version history — bump PROMPT_ID + add a line here on every change:
# 0  wikipedia-search-v0: minimal floor — name the tool and say to use it for
#    factual questions; no stop/quote/citation/evidence-over-memory rules.
# 1  wikipedia-search-v1: reasonable-effort section — search before answering,
#    evidence over memory, query refinement, lead-then-cite, abstain on miss.
# 2  wikipedia-search-v2: v1 + generalizable search-competence behaviors from
#    first-principles RCA of v1's e2e misses — read all results, decompose
#    indirect references (find the entity, then search it by name), diversify
#    queries on a miss (new angle, not a reword), never invent a name to search.
#    Result (run_006): NOT adopted. On the validated suite v0 ≈ v1 ≈ v2 (all
#    e2e 0.909; rq1 differences are n=11 noise — minimal v0 scored highest) and
#    a max_uses=10 ablation (run_009) didn't raise e2e. The prompt isn't the
#    bottleneck at this eval's resolution — the e2e gain came from the eval
#    reroute. Kept v1 (prefer shorter at equal perf; v1 keeps the principled
#    evidence-over-memory/abstention guidance). v0/v2 text in git history.
# 3  wikipedia-search-v3: v1 + ONE targeted steer (isolated) — on a miss, change
#    the angle (sub-event / other entity / new keywords) instead of rewording.
#    Aimed at the snippet-channel limitation: a fact absent under one phrasing
#    can surface under another (v2@10 showed post2026_031 is reachable that way).
#    A 4/3-seed v1-vs-v3 study (logs/seed_study.json) found them indistinguishable
#    (mean e2e 0.886 vs 0.909; post2026_031 unsolved by both — retrieval-channel-
#    limited, not promptable here). ADOPTED as current: not worse than v1, and a
#    cheap, defensible, generalizable hedge against the snippet limitation.
PROMPT_ID = 3
SEARCH_SECTION_VERSION = "wikipedia-search-v3"
SEARCH_SECTION = """\
<wikipedia_search>
You have a search_wikipedia tool that returns Wikipedia article titles with \
short snippets. For factual questions, these search results are your only \
source of truth in this conversation.

- Before answering a factual question, search. Never answer from memory, \
even when confident: your knowledge may be wrong or outdated.
- You have a limited number of searches per question. Make each query count. \
When a search misses, change the angle — search the specific sub-event, the \
other entity involved, or different keywords — rather than rewording the same \
query.
- If search results contradict what you remember, report what the results say.
- When you answer: lead with a short, direct answer to the question, then \
support it with verbatim quotes from the search results, naming each article \
(According to "Article title": "...").
- If the search results do not contain the needed information, say so plainly \
rather than guessing. If tool errors prevented retrieval, report that instead.
</wikipedia_search>
"""

SYSTEM_PROMPT = PREAMBLE + "\n" + SEARCH_SECTION

CLOSED_BOOK_SYSTEM = """\
Answer the question from your own knowledge, accurately and concisely. Lead \
with a short, direct answer. If you do not know the answer, say so plainly \
rather than guessing.
"""

BACKSTOP_MESSAGE = (
    "Answer now, based on the evidence gathered so far. Do not call any more tools."
)


def build_tools(max_uses: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "search_wikipedia",
            "description": (
                "Search Wikipedia and get a list of article titles with snippets. "
                "Use short keyword queries (entity names work best). You may "
                f"call this tool at most {max_uses} times per question."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords"},
                },
                "required": ["query"],
            },
        },
    ]


@dataclass
class AgentResult:
    answer: str | None  # the agent's final text reply, or None on failure
    prompt_version: str = SEARCH_SECTION_VERSION
    max_uses: int = DEFAULT_MAX_USES
    # How the run ended: "model" (agent chose to answer) or "backstop" (turn
    # backstop exhausted, reply forced with tool_choice "none").
    stop_path: str = ""
    # True if the model used its entire search budget (searches_used reached
    # max_uses). Reframed from the old "attempted to exceed the cap" flag, which
    # was structurally always False: the cap is stated in the tool description
    # and the model obeys it, so it never tries to go over. Budget-exhausted is
    # the meaningful signal — how often the question consumed all the searches.
    budget_exhausted: bool = False
    # Complete conversation: every user, assistant (text/thinking/tool_use),
    # and tool_result turn, in API wire format. Single source of truth for
    # review, judging, and groundedness checks.
    transcript: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    api_calls: int = 0
    tool_calls: int = 0  # search calls executed (excludes over-cap attempts)
    latency_s: float = 0.0
    error: str | None = None


def _cached_system(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _serialize_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the message list (which holds SDK content-block objects for
    assistant turns) into plain JSON-serializable dicts."""
    out = []
    for m in messages:
        content = m["content"]
        if not isinstance(content, str):
            content = [
                b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b
                for b in content
            ]
        out.append({"role": m["role"], "content": content})
    return out


def _track(result: AgentResult, response: Any) -> None:
    result.api_calls += 1
    result.input_tokens += response.usage.input_tokens
    result.output_tokens += response.usage.output_tokens
    result.cache_read_tokens += response.usage.cache_read_input_tokens or 0


def _text_of(response: Any) -> str | None:
    text = "\n".join(b.text for b in response.content if b.type == "text").strip()
    return text or None


async def answer_with_tools(
    client: AsyncAnthropic,
    wiki: WikiClient,
    question: str,
    max_uses: int = DEFAULT_MAX_USES,
) -> AgentResult:
    result = AgentResult(answer=None, max_uses=max_uses)
    tools = build_tools(max_uses)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    searches_used = 0
    start = time.monotonic()

    for _turn in range(MAX_TURNS):
        response = await client.messages.create(
            model=AGENT_MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=_cached_system(SYSTEM_PROMPT),
            tools=tools,
            messages=messages,
        )
        _track(result, response)
        messages.append({"role": "assistant", "content": response.content})

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            # Standard semantics: no tool call — this text is the answer.
            result.answer = _text_of(response)
            result.stop_path = "model"
            if result.answer is None:
                result.error = f"Empty final response (stop_reason={response.stop_reason})"
            break

        tool_results = []
        for tu in tool_uses:
            if searches_used >= max_uses:
                # Harness backstop: the model is told the cap and obeys it, so
                # this rarely fires; if it does, return an error result rather
                # than another search. (budget_exhausted is computed below.)
                out = (
                    f"Error: search limit reached ({max_uses} searches per "
                    "question). Answer now based on the evidence you have."
                )
                is_error = True
            else:
                searches_used += 1
                result.tool_calls += 1
                try:
                    out = await wiki.search(**tu.input)
                    is_error = False
                except Exception as exc:  # tool failure goes back to the model
                    out, is_error = f"Tool error: {exc}", True
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": out,
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": tool_results})
    else:
        # Backstop: force a text reply (no tools allowed).
        messages.append({"role": "user", "content": BACKSTOP_MESSAGE})
        response = await client.messages.create(
            model=AGENT_MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=_cached_system(SYSTEM_PROMPT),
            tools=tools,
            tool_choice={"type": "none"},
            messages=messages,
        )
        _track(result, response)
        messages.append({"role": "assistant", "content": response.content})
        result.answer = _text_of(response)
        result.stop_path = "backstop"
        if result.answer is None:
            result.error = f"Empty backstop response (stop_reason={response.stop_reason})"

    result.budget_exhausted = searches_used >= max_uses
    result.transcript = _serialize_transcript(messages)
    result.latency_s = time.monotonic() - start
    return result


async def answer_closed_book(client: AsyncAnthropic, question: str) -> AgentResult:
    """Baseline: same model, no tools at all. Measures parametric memory.

    Thinking and max_tokens match the tools condition so the conditions
    differ in exactly one variable (retrieval); otherwise a tools-vs-
    closed-book delta would bundle "retrieval helped" with "thinking helped".
    """
    result = AgentResult(answer=None, max_uses=0)
    start = time.monotonic()

    response = await client.messages.create(
        model=AGENT_MODEL,
        max_tokens=8000,
        thinking={"type": "adaptive"},
        system=_cached_system(CLOSED_BOOK_SYSTEM),
        messages=[{"role": "user", "content": question}],
    )
    _track(result, response)
    result.answer = _text_of(response)
    result.stop_path = "model"
    if result.answer is None:
        result.error = f"Empty response (stop_reason={response.stop_reason})"
    result.transcript = _serialize_transcript(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response.content},
        ]
    )
    result.latency_s = time.monotonic() - start
    return result
