"""Eval datasets.

Built-in: a deterministic sample of the HotpotQA dev set, fetched via the
Hugging Face datasets-server rows API (no extra deps, no 45 MB dump download).

Custom sets: any JSONL file with one question per line (see load_jsonl_set),
or a loader registered programmatically via register_eval_set. The CLI's
--sets flag accepts registered names and .jsonl paths interchangeably.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_PARAMS = {
    "dataset": "hotpotqa/hotpot_qa",
    "config": "distractor",
    "split": "validation",
}
PAGE_SIZE = 100  # API maximum
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


@dataclass
class Question:
    qid: str
    question: str
    gold_answer: str
    qtype: str  # e.g. "bridge" (chained hops) or "comparison"
    level: str  # easy / medium / hard
    eval_set: str = ""  # which eval set this question came from
    extra: dict[str, Any] = field(default_factory=dict)  # set-specific fields


def _fetch_page(offset: int) -> dict[str, Any]:
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"hotpot_page_{offset}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    resp = httpx.get(
        HF_ROWS_URL,
        params={**HF_PARAMS, "offset": offset, "length": PAGE_SIZE},
        timeout=60.0,
        follow_redirects=True,
    )
    resp.raise_for_status()
    data = resp.json()
    cache.write_text(json.dumps(data))
    return data


def load_hotpot_sample(n: int, seed: int = 0) -> list[Question]:
    """A fixed-seed sample so eval runs are comparable across system changes."""
    first = _fetch_page(0)
    total = first["num_rows_total"]
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(total), n))

    rows: dict[int, dict[str, Any]] = {}
    for offset in sorted({i - i % PAGE_SIZE for i in indices}):
        page = first if offset == 0 else _fetch_page(offset)
        for r in page["rows"]:
            rows[r["row_idx"]] = r["row"]

    return [
        Question(
            qid=rows[i]["id"],
            question=rows[i]["question"],
            gold_answer=rows[i]["answer"],
            qtype=rows[i].get("type", "?"),
            level=rows[i].get("level", "?"),
            eval_set="hotpot",
        )
        for i in indices
    ]


def load_jsonl_set(
    path: str | Path,
    n: int | None = None,
    seed: int = 0,
    name: str | None = None,
    split: str | None = None,
) -> list[Question]:
    """Custom eval set: one JSON object per line with required ``question``
    and ``gold_answer`` keys; optional ``qid``, ``qtype``, ``level``. Any
    other keys are preserved on Question.extra (and in eval records) for
    error analysis. With n set, takes a fixed-seed sample (all if n >= size).
    With ``split`` set, keeps only rows whose ``split`` field matches (used to
    separate the dev and held-out partitions of the primary strata).
    """
    path = Path(path)
    name = name or path.stem
    known = {"qid", "question", "gold_answer", "qtype", "level"}
    questions = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if split is not None and row.get("split") != split:
            continue
        questions.append(
            Question(
                qid=str(row.get("qid", f"{name}_{i:04d}")),
                question=row["question"],
                gold_answer=str(row["gold_answer"]),
                qtype=row.get("qtype", "?"),
                level=row.get("level", "?"),
                eval_set=name,
                extra={k: v for k, v in row.items() if k not in known},
            )
        )
    if n is not None and n < len(questions):
        indices = sorted(random.Random(seed).sample(range(len(questions)), n))
        questions = [questions[i] for i in indices]
    return questions


# ---------------------------------------------------------------------------
# Eval-set registry. A loader takes (n, seed) and returns Questions; n=None
# means "the whole set" (loaders that must sample, like hotpot, reject it).
# Register new sets here or from experiment code via register_eval_set.
# ---------------------------------------------------------------------------

Loader = Callable[[int | None, int], list[Question]]

SETS_DIR = Path(__file__).resolve().parent.parent / "sets"


def _hotpot_loader(n: int | None, seed: int) -> list[Question]:
    if n is None:
        raise ValueError("the hotpot set needs an explicit count, e.g. hotpot:100")
    return load_hotpot_sample(n, seed=seed)


def _jsonl_loader(path: Path, name: str, split: str | None = None) -> Loader:
    def load(n: int | None, seed: int) -> list[Question]:
        return load_jsonl_set(path, n=n, seed=seed, name=name, split=split)

    return load


EVAL_SETS: dict[str, Loader] = {
    # Burned (closed-book 70%, 2026-06-12): search-mechanics smoke test and
    # disproved-candidate mine only — not part of the default suite.
    "hotpot": _hotpot_loader,
    # Post-cutoff single-hop, 13 questions (qtype=changed). Rerouted from the
    # full candidate pool by the burn+tune triage (see sets/decisions.jsonl):
    # leaked rows dropped, gold-bearing-only rows sent to *_sim. Carries a
    # dev/held-out split; "post2026_single" is the dev partition.
    "post2026_single": _jsonl_loader(
        SETS_DIR / "post2026_single_hop.jsonl", "post2026_single", split="dev"
    ),
    "post2026_single_heldout": _jsonl_loader(
        SETS_DIR / "post2026_single_hop.jsonl", "post2026_single_heldout", split="heldout"
    ),
    # Post-cutoff multi-hop (bridge), 17 questions. Same triage; dev partition.
    "post2026_multi": _jsonl_loader(
        SETS_DIR / "post2026_multi_hop.jsonl", "post2026_multi", split="dev"
    ),
    "post2026_multi_heldout": _jsonl_loader(
        SETS_DIR / "post2026_multi_hop.jsonl", "post2026_multi_heldout", split="heldout"
    ),
    # Single-hop questions whose gold surfaces only via a gold-bearing query
    # (not productionizable live) — simulated-only, for rq2_sim_acc. Fixtures
    # captured with targeted queries. Not split (diagnostic slice).
    "post2026_single_sim": _jsonl_loader(
        SETS_DIR / "post2026_single_sim.jsonl", "post2026_single_sim"
    ),
    # Multi-hop questions that are unreachable via live search (evidence
    # never surfaces in snippets the agent could find) but revived for the
    # simulated-retrieval eval: fixtures captured with targeted queries.
    "post2026_multi_sim": _jsonl_loader(
        SETS_DIR / "post2026_multi_sim.jsonl", "post2026_multi_sim"
    ),
    # Disproved facts, 4 questions (qtype=disproved): closed-book gave a
    # confident wrong answer, current Wikipedia contradicts it.
    "disproved": _jsonl_loader(SETS_DIR / "disproved_facts.jsonl", "disproved"),
}

# The default suite: a compact 20-run iteration suite over the DEV partition,
# one condition per stratum. The live sets run under `tools` (e2e/rq1, and
# multi_hop for the bridge set — the priority metrics); the *_sim and disproved
# slices run `simulated` (rq2/memory_conflict, their only condition). Fixed-seed
# samples keep it comparable across prompt versions. Held-out partitions are
# excluded (reserved to detect overfitting); hotpot excluded as burned. Requires
# fixtures_sim.json to cover the sampled simulated qids — build/extend with:
#   python -m wikiqa.fixture <set> <out> --merge
# To run the full sets instead, pass --sets/--conditions explicitly.
DEFAULT_SUITE_PLAN: list[tuple[str, str]] = [
    ("post2026_single:6", "tools"),          # e2e + rq1, single-hop (6)
    ("post2026_multi:5", "tools"),           # e2e + rq1 + multi_hop, bridge (5)
    ("post2026_single_sim:4", "simulated"),  # rq2, single-hop unreachable-live (4)
    ("post2026_multi_sim:3", "simulated"),   # rq2, multi-hop unreachable-live (3)
    ("disproved:2", "simulated"),            # rq2 + memory conflict (2)
]
DEFAULT_SUITE = ",".join(spec for spec, _ in DEFAULT_SUITE_PLAN)
DEFAULT_FIXTURES = SETS_DIR / "fixtures_sim.json"


def register_eval_set(name: str, loader: Loader) -> None:
    EVAL_SETS[name] = loader


def parse_set_specs(spec: str) -> list[tuple[str, int | str | None]]:
    """Parse a --sets value like "post2026_single:all,hotpot:5".

    Each comma-separated entry is ``name_or_path[:count]`` where count is an
    integer or "all". Returns (name, count) pairs with count None when omitted
    (the caller substitutes its default).
    """
    specs: list[tuple[str, int | str | None]] = []
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, count = entry.rpartition(":")
        if sep and (count.isdigit() or count == "all"):
            specs.append((name, int(count) if count.isdigit() else "all"))
        else:
            specs.append((entry, None))
    return specs


def load_eval_sets(
    specs: list[tuple[str, int | str | None]],
    default_n: int = 20,
    seed: int = 0,
) -> list[Question]:
    """Load and concatenate eval sets from parsed specs.

    Each name resolves to a registered loader first, then to a .jsonl file
    path. A count of None uses default_n; "all" takes the entire set.
    """
    questions: list[Question] = []
    for name, count in specs:
        n: int | None = default_n if count is None else None if count == "all" else count
        if name in EVAL_SETS:
            questions.extend(EVAL_SETS[name](n, seed))
            continue
        path = Path(name)
        if path.suffix == ".jsonl":
            if not path.exists():
                raise FileNotFoundError(f"eval set file not found: {name}")
            questions.extend(load_jsonl_set(path, n=n, seed=seed))
        else:
            raise ValueError(
                f"unknown eval set {name!r}; registered sets: "
                f"{sorted(EVAL_SETS)}, or pass a .jsonl path"
            )
    return questions
