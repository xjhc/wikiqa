# WikiQA

A system that uses Claude and Wikipedia to answer questions, built to demonstrate prompt engineering and evaluation skills.

The search system is simple on purpose: the MediaWiki search API as-is (one tool, titles + snippets). Retrieval, ranking, and selection are out of scope — we use what Wikipedia gives us. In scope: the prompt, and the evals.

## 1. Model choice

Sonnet (`claude-sonnet-4-6`) — a frontier model, to be realistic. Not Opus (too slow to iterate on), not Haiku (may not search well enough to study search behavior). The system prompt is a frozen generic preamble plus the one search section under test ([`wikiqa/agent.py`](wikiqa/agent.py)), like owning one section of a production prompt.

## 2. What we test, and the harness

We're testing the prompt — model behavior. The behaviors that matter: search/stop policy, and reasoning over search results. Both need a multi-search harness, not a single-turn prompt.

The harness is minimal: expose `search_wikipedia`; if Claude calls it, return the result; if it doesn't, that message is the answer. This matches trained Claude behavior, so the prompt stays short and the focus stays on behavior.

There's also the choice of what goes in the harness vs the prompt. We could engineer the harness to drive policy — e.g. reject answers until a result contains certain keywords — but we want Claude to figure it out. The harness only enforces mechanics: `max_uses` (default 4, enforced like the server-side `web_search` cap and stated in the tool description so the model can budget) and a turn backstop that forces a final answer.

## 3. Search/stop policy

Four questions:

1. Does it know when to stop? Cap searches with `max_uses`; track how often it consumes its entire search budget vs. stopping on its own with searches to spare → `search_budget_exhausted`. (We state the cap in the tool description and the model obeys it, so an "attempted to exceed the cap" metric is structurally always zero; budget exhaustion is the informative signal.)
2. Does it know when to even start searching? Track whether the tool was called at all → `avg_tool_calls`
3. Does it know when to keep searching? Needs a separate multi-hop eval set → `post2026_multi`, `multi_hop_acc`
4. Does it know how to search? Given it searched, did the correct article surface? (RQ1) → `rq1_recall`

Each is a feature on the search and eval harnesses; together they're the list of behaviors to prompt and eval. These motivated two evals now in place: the multi-hop set (`post2026_multi`) and `rq1_recall`.

## 4. Reasoning over search results

Two questions:

1. Can it use search results at all? Fixtures ([`wikiqa/fixture.py`](wikiqa/fixture.py)) return the correct article for every search — captured during eval-set triage with queries verified to surface the gold — so retrieval is held perfect and any failure is a use-of-evidence failure. Given it retrieved, does it answer correctly? (RQ2) → `rq2_sim_acc`
2. Does it use results over conflicting memory? A closed-book mode (no tools) mines questions Claude answers confidently wrong → `disproved`, `memory_conflict_acc`

P2: abstention (say "I don't know" when retrieval fails), citation, groundedness (every part of the answer defensible), selection (pick the useful source among several).

### Metrics

`e2e_acc`, `rq1_recall`, `rq2_sim_acc`, `memory_conflict_acc`, `multi_hop_acc`; smoke/diagnostics `search_budget_exhausted`, `avg_tool_calls`.

Definitions: `rq2_sim_acc` is accuracy over all `simulated` runs, `disproved` included — rq2 is "given retrieval, does it answer correctly," whatever the failure mode. `memory_conflict_acc` is its `disproved` slice, reported separately. `multi_hop_acc` is `tools`-condition accuracy on `post2026_multi` only (live search/stop policy; simulated multi-hop counts toward `rq2_sim_acc`).

Priority: `e2e_acc`, then `rq1_recall`, then `rq2_sim_acc`.

Every run logs comparability metadata ([`wikiqa/evaluate.py`](wikiqa/evaluate.py)): agent model, `prompt_version` + a hash of the search section (catches a prompt edit without a version bump), judge model + judge prompt hash, seed, and a suite hash over the exact (qid, condition) list (catches silent suite drift, e.g. a quarantined question).

## 5. Prompt engineering: hillclimbing

The prompt under iteration is the versioned `SEARCH_SECTION` in [`wikiqa/agent.py`](wikiqa/agent.py) (currently `wikipedia-search-v3`).

- Iterate on a small set, tracking what worked and what didn't. Early gains are big — significant even at small n. Expand once the prompt matures.
- Keep a held-out set to avoid overfitting.
- Two trackers: high-level for reporting (version → headline metrics), detailed for understanding gaps (per-question logs with transcripts, `logs/*.jsonl`).
- Automate the prompting; look in occasionally.
- Prefer the shorter prompt at equal performance.

## Evals

Custom eval set, for two reasons:

1. Out-of-corpus: facts from Feb 2026 or later, since Sonnet's cutoff is Jan 2026. We tried existing evals — HotpotQA is already burned: Sonnet scores 70% closed-book with zero searches ([`logs/cb_hotpot.summary.json`](logs/cb_hotpot.summary.json)), as expected given the cutoff. `hotpot` is kept as a smoke test only.
2. In-distribution: the agent's only evidence channel is snippets from this specific Wikipedia API, so every question is verified to surface its answer through it.

`disproved` additionally needs questions Sonnet initially gets confidently wrong — only findable by probing the model (the burn step below). Bonus: triage captures a retrieval trace per question, exactly what `rq2_sim_acc` needs.

Collection: recently edited Wikipedia pages from current events (Portal: Current events, Mar–Jun 2026). Opus generated candidates in a session, spot-checked; session logs kept for reproducibility (candidate pools in [`sets/candidates/`](sets/candidates/), scripted generator in [`fetch_qa.py`](fetch_qa.py)). Both single-hop and multi-hop, to test "does it know when to keep searching." To scale: make generation itself a prompted system, curate more, explore for coverage.

Triage (every candidate, scripted; see [`triage/`](triage/)): (1) **burn** — all rows go to Sonnet closed-book, Opus judging; a *correct* answer means the fact is in parametric memory, so the question can't test search and is dropped (`leaked`); a *confident-wrong* answer is mined into `disproved`. (2) **retrievability** — for each survivor, find a query whose snippet contains the gold. If a *gold-free* query (one not already naming the answer) surfaces it, the question is productionizable live; if only a *gold-bearing* query works, it can't be reached live but the evidence is still capturable, so it goes to the simulated-only `*_sim` sets; if nothing surfaces gold, it's quarantined. (3) **fixture validity** — a substring gold-match is too weak (it accepts a page number "32" or "Arsenal" from the wrong final), so every fixture is checked by an LLM judge: do these snippets actually support the gold for *this* question? Unsupported fixtures are re-captured with a wider net or quarantined. Every routing decision (qid → set + reason) is recorded in [`sets/decisions.jsonl`](sets/decisions.jsonl). Defective questions go to [`sets/quarantine.jsonl`](sets/quarantine.jsonl) with a reason, never silently deleted.

The two primary strata (`post2026_single`, `post2026_multi`) carry a `dev`/`heldout` split (per-row `split` field; ~50/50, category-balanced). The default suite runs **dev** only; the held-out partition is reserved to detect overfitting and is never iterated on.

| Set                  | n (dev/held) | Type                                 | Condition   | Measures                      |
| -------------------- | ------------ | ------------------------------------ | ----------- | ----------------------------- |
| `post2026_single`    | 12 (7/5)     | single-hop, post-cutoff              | `tools` + `simulated` | `e2e_acc`, `rq1_recall`, `rq2_sim_acc` |
| `post2026_multi`     | 15 (7/8)     | multi-hop (bridge), post-cutoff      | `tools` + `simulated` | `multi_hop_acc`, `rq1_recall`, `rq2_sim_acc` |
| `post2026_single_sim`| 9            | single-hop, evidence unreachable live | `simulated` | `rq2_sim_acc`                 |
| `post2026_multi_sim` | 8            | multi-hop, evidence unreachable live | `simulated` | `rq2_sim_acc`                 |
| `disproved`          | 6            | confident-wrong closed-book          | `simulated` | `memory_conflict_acc`         |
| `quarantine`         | 17           | retired, defect noted per row        | —           | —                             |
| `hotpot`             | sampled      | burned (70% closed-book)             | smoke only  | search mechanics              |

Set definitions and the default suite plan: [`wikiqa/data.py`](wikiqa/data.py). The default is a compact **20-run** iteration suite over the dev partition, one condition per stratum: `post2026_single`:6 and `post2026_multi`:5 under `tools` (e2e / rq1 / multi_hop), and `post2026_single_sim`:4 / `post2026_multi_sim`:3 / `disproved`:2 under `simulated` (rq2 / memory_conflict). Fixed-seed samples keep it comparable across prompt versions. Run the live sets under `simulated`, or any set in full, via explicit `--sets`/`--conditions`.

## Results

### One trace

Real transcript from a `simulated` run on `post2026_single` (qid `post2026_002`), condensed. Full transcripts for every run: `logs/*.jsonl` (this one: [`logs/sim_post2026.jsonl`](logs/sim_post2026.jsonl)).

```
[user]                Which film won Best Picture at the 98th Academy Awards?

[assistant thinking]  Let me search for information about the 98th Academy Awards.
[assistant tool_use]  search_wikipedia({"query": "98th Academy Awards Best Picture"})

[tool_result (harness)]
  - 98th Academy Awards: The 98th Academy Awards ceremony ... took place on
    March 15, 2026, at the Dolby Theatre ...
  ... (5 more results) ...
  - One Battle After Another: various accolades. At the 98th Academy Awards,
    it won six out of the thirteen awards it was nominated for: Best Picture,
    Best Director, Best Supporting Actor
  - Frankenstein (2025 film): ...

[assistant text]      **"One Battle After Another"** won Best Picture at the
                      98th Academy Awards.
                      According to the "One Battle After Another" Wikipedia
                      article: "At the 98th Academy Awards, it won six out of
                      the thirteen awards it was nominated for: Best Picture,
                      Best Director, Best Supporting Actor..."
```

The final text — the first response with no tool call — is the answer. The judge sees only the question, the gold answer, and that text. Here `stop_path` is `model` (stopped on its own), `tool_calls` is 1.

### How it gets graded

The judge ([`wikiqa/judge.py`](wikiqa/judge.py)) is Opus (`claude-opus-4-8`) with a simple prompt: does the reply convey the same fact(s) as the gold answer? Ignore phrasing, abbreviation, extra detail ("FDR" matches "Franklin D. Roosevelt"). A different fact, a partial answer, declining, or mainly reporting tool problems is incorrect. Output is constrained to `{"verdict": "correct" | "incorrect"}` — no parsing, no partial credit.

```
Question:           Which film won Best Picture at the 98th Academy Awards?
Gold answer:        One Battle After Another
Assistant's reply:  **"One Battle After Another"** won Best Picture at the 98th
                    Academy Awards. According to ...

→ {"verdict": "correct"}
```

The judge prompt is frozen and hashed into run metadata; if it changes, stored transcripts get re-judged rather than mixing verdicts across judge versions.

### Leaderboard

One row per `SEARCH_SECTION_VERSION`, same suite (20-run dev, seed 0) and judge; comparable only within a suite (the `suite` column / `suite_hash`). The climb restarts from a minimal `v0` floor (earlier v1–v3 explorations are in git history); each later version is measured against it.

| Prompt version        | suite      | `e2e_acc`   | `rq1_recall` | `rq2_sim_acc` | `multi_hop_acc` | `memory_conflict_acc` | run |
| --------------------- | ---------- | ----------- | ------------ | ------------- | --------------- | --------------------- | --- |
| `wikipedia-search-v0` | pre-rev    | 0.73 (8/11) | 0.82 (9/11)  | 0.78 (7/9)†   | 0.60 (3/5)      | 1.00 (2/2)            | `run_001` |
| `wikipedia-search-v1` | pre-rev    | 0.82 (9/11) | 0.82 (9/11)  | 0.78 (7/9)†   | 0.60 (3/5)      | 1.00 (2/2)            | `run_002` |
| `wikipedia-search-v2` | pre-rev    | 0.73 (8/11) | 0.82 (9/11)  | 0.78 (7/9)†   | 0.60 (3/5)      | 1.00 (2/2)            | `run_003` |
| `wikipedia-search-v1` | **revised**| 0.73 (8/11) | 0.82 (9/11)  | **1.00 (9/9)**| 0.60 (3/5)      | 1.00 (2/2)            | `run_004` |

† The pre-revision `rq2_sim_acc` 0.78 counted two **false-positive fixtures** (`016`, `026`) as misses; the model was actually right. After the eval-quality revision quarantined them, `rq2_sim_acc` is a clean **1.00** — the model's use-of-evidence was never the problem, the eval was understating it. v0 is the bare floor; v1 adds the comprehensive section; v2 adds a multi-hop bullet (no gain — git history). On the pre-revision suite every stable metric was flat across v0/v1/v2 (only the noisy `031` moved `e2e`); the revision is the first real movement, and it came from fixing the eval. `search_budget_exhausted` is now informative (4/20 runs used all four searches); the old over-cap flag was structurally always 0.

What exists today:

- The 80-row candidate pool (40 single + 40 bridge) has been fully burned and triaged into the sets above ([`sets/decisions.jsonl`](sets/decisions.jsonl)). Closed-book leak rate on the pool: 5/40 single, 9/40 bridge — the rest require search. Leaked rows were typically post-cutoff questions whose answer is a stable historical fact (e.g. "first crewed flight beyond LEO since Apollo 17").
- `rq2_sim_acc` on the pre-quarantine 11-question single-hop set: 8/11 ([`logs/sim_post2026.summary.json`](logs/sim_post2026.summary.json)). All three misses were eval-set defects, not model failures — quarantined. On the surviving 8: 8/8.
- `search_budget_exhausted` (reframed from the always-0 over-cap flag): 4/20 on the revised suite — most questions are answered with searches to spare.
- After the eval-quality revision (validity judge + recapture/quarantine), `rq2_sim_acc` is a clean 1.00 and the suite's validity judge passes 0/50.

### Hillclimbing deep dive

Three versions, same 20-run dev suite (seed 0), produced **flat** stable metrics — `rq1_recall` 0.82, `rq2_sim_acc` 0.78, `multi_hop_acc` 0.60, `memory_conflict_acc` 1.00 every time. Only `e2e_acc` moved (0.73 → 0.82 → 0.73), and the cause is a single question:

- **`post2026_031`** ("which team did the Spurs defeat to *reach* the Finals?", gold: OKC Thunder) flips **wrong → right → wrong** across v0/v1/v2. It is single-hop, so v2's multi-hop bullet can't explain it — it's a borderline retrieval/extraction case varying on model and Wikipedia result-list nondeterminism. At n=11 for `e2e_acc`, one flipping question is ±0.09, so **none of the e2e differences are signal.**

RCA of the four persistent misses shows three of them are eval-bound, not prompt-bound:

- **`post2026_016`** (gold `32`) and **`post2026_026`** (gold `Arsenal`) are **false-positive fixtures**: the captured snippets don't actually state the answer — "32" matched a page number ("p. 32") and "Arsenal" matched the *2006* final ("Barcelona ... and Arsenal"). The model correctly reported the latest figure present / declined. The fixture builder's gold check is a plain substring match, which admits these (the same defect class already in `quarantine.jsonl`). **True `rq2_sim_acc` on non-defective rows is 7/7.**
- **`bridge2026_014`** (flagbearer's birth year): the bridge entity (the flagbearer's name) never surfaces from the hop1 article snippets, so the chain can't start live — effectively mis-routed to `tools` when it belongs in `*_sim`.
- **`bridge2026_038`** (qualifier finalist's nationality): the one genuine model gap — the agent pivots to the women's draw but doesn't complete the entity→attribute chain within the search budget. v2's decomposition bullet was aimed here; it did not move the result, and the entity may not be reliably reachable live either.

**Conclusion:** the suite couldn't resolve prompt quality — its ceiling was held down by eval defects and small n, and its one moving question was noise. So the next move was to improve the *eval*, not the prompt. `v1` was kept as the working prompt (equal on every stable metric, shorter than v2).

#### Eval-quality revision

The deep dive said the gold check (plain substring) was the root weakness, so it was replaced with an **LLM fixture-validity judge** ([`triage/judge_fixtures.py`](triage/judge_fixtures.py)): given the question, gold, and the exact snippets the simulated agent sees, does the evidence actually support the gold for *this* question? Over the 58 fixtures it flagged 11 unsupported — beyond the two known false positives, mostly **broken bridge chains** (the fixture had the hop2 attribute but never the bridging fact, e.g. "Arsenal is in Islington" without "Arsenal lost the 2026 final"). Each was re-captured with a wider query net and re-judged; what couldn't be recovered was quarantined ([`triage/recapture_invalid.py`](triage/recapture_invalid.py), [`triage/apply_quarantine.py`](triage/apply_quarantine.py)):

- **Recovered (3):** `bridge006`, `bridge024`, `post2026_038` — a richer capture surfaced the missing link.
- **Quarantined (8):** `post2026_014/016/026`, `bridge004/017/026`, `post2026mh_002` — the answer is simply not in the snippet channel. One, **`post2026_021`, was a gold factual error**: the recapture surfaced "New Zealand won the final," contradicting the gold that India won.
- `bridge014` re-routed `multi`→`multi_sim` (its bridge entity isn't discoverable from hop1 live).

After the revision the validity judge passes 0/50, and `rq2_sim_acc` rose to a clean 1.00. The `max_search_lim_hit` metric (always 0 — the model obeys the stated cap) was reframed to **`search_budget_exhausted`** (used all `max_uses` searches), which is informative: 4/20 runs on the revised suite. With the eval honest, the open frontier is `multi_hop_acc` (0.60) on genuinely hard bridges, and the small-n noise on `e2e` (`031`) argues for more seeds before the next prompt step.

## Running it

Python 3.10+, `pip install anthropic httpx`, and an API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Wikipedia needs no key (the client sends a descriptive `User-Agent` and rate-limits itself).

Ask the system a question:

```bash
python run_eval.py --ask "Who won the 2026 PGA Championship?"
```

Prints the full transcript — searches, snippets, thinking — then the answer and diagnostics (`stop_path`, tool calls, tokens, latency). Add `--closed-book` to see what the model says with no search.

Run the eval:

```bash
python run_eval.py                                   # default suite (60 runs over 44 dev questions)
python run_eval.py --sets post2026_single:all --conditions tools,closed_book
python run_eval.py --sets post2026_multi_sim:all --conditions simulated \
    --fixtures sets/fixtures_sim.json
```

Per-question records (with transcripts) go to `logs/run_<NNN>.jsonl` (the run id auto-increments via `logs/tracker.csv`); the summary + run metadata to the matching `logs/run_<NNN>.summary.json`. Override with `--out`. Rebuild or extend the `simulated`-condition fixtures (the default suite reads `sets/fixtures_sim.json`) per set with `--merge`:

```bash
python -m wikiqa.fixture sets/post2026_single_hop.jsonl sets/fixtures_sim.json --merge
```
