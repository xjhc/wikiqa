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

The prompt under iteration is the versioned `SEARCH_SECTION` in [`wikiqa/agent.py`](wikiqa/agent.py) (currently `wikipedia-search-v1`).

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
| `post2026_multi`     | 13 (5/8)     | multi-hop (bridge), post-cutoff      | `tools` + `simulated` | `multi_hop_acc`, `rq1_recall`, `rq2_sim_acc` |
| `post2026_single_sim`| 9            | single-hop, evidence unreachable live | `simulated` | `rq2_sim_acc`                 |
| `post2026_multi_sim` | 10           | multi-hop, evidence unreachable live | `simulated` | `rq2_sim_acc`                 |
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

Same 20-run dev suite (seed 0, `suite_hash 804b73ef`) and judge. (Earlier runs on prior suites were discarded as each eval fix changed the composition — see Learnings.)

| Prompt version        | `max_uses` | `e2e_acc`    | `rq1_recall`  | `rq2_sim_acc` | `multi_hop_acc` | `memory_conflict_acc` | `search_budget_exhausted` | run |
| --------------------- | ---------- | ------------ | ------------- | ------------- | --------------- | --------------------- | ------------------------- | --- |
| `wikipedia-search-v0` | 4          | 0.91 (10/11) | 1.00 (11/11)  | 1.00 (9/9)    | 1.00 (5/5)      | 1.00 (2/2)            | 0/20                      | `run_008` |
| `wikipedia-search-v1` | 4          | 0.91 (10/11) | 0.82 (9/11)   | 1.00 (9/9)    | 1.00 (5/5)      | 1.00 (2/2)            | 1/20                      | `run_007` |
| `wikipedia-search-v2` | 4          | 0.91 (10/11) | 0.91 (10/11)  | 1.00 (9/9)    | 1.00 (5/5)      | 1.00 (2/2)            | 3/20                      | `run_006` |
| `wikipedia-search-v2` | 10         | 0.91 (10/11) | 1.00 (11/11)  | 1.00 (9/9)    | 1.00 (5/5)      | 1.00 (2/2)            | 1/20                      | `run_009` |

The honest result: **the prompt is not the lever.** All three versions score **e2e 0.909** (and `rq2`/`multi_hop`/`memory_conflict` are saturated); the only variation is `rq1_recall` (v0 1.00, v1 0.82, v2 0.91), which is 1–2 questions at n=11 — noise, and the minimal **v0 scored highest**. The e2e gain over the earlier suites (0.73 → 0.91) came entirely from the **eval reroute** (moving the two live-unsolvable bridges to `*_sim`), not from prompt text. v2's first-principles search behaviors (read-all, decompose, diversify-on-miss, don't-invent-names) are sound and should help on harder/held-out questions, but this suite can't resolve them. The lone e2e miss is `post2026_031` (the NBA conference-finals opponent — not in any snippet at budget 4) for all three prompts. The **`max_uses=10` ablation** is telling: e2e stays 0.909, but the miss *moves* from `031` to `002` (`avg_tool_calls` 2.5 → 3.5) — more budget reshuffles the noisy borderline question rather than converting to accuracy. So `v2` is **not adopted**; `v1` stays (equal performance, and it keeps the principled evidence-over-memory/abstention guidance a harder eval would reward).

What exists today:

- The 80-row candidate pool (40 single + 40 bridge) has been fully burned and triaged into the sets above ([`sets/decisions.jsonl`](sets/decisions.jsonl)). Closed-book leak rate on the pool: 5/40 single, 9/40 bridge — the rest require search. Leaked rows were typically post-cutoff questions whose answer is a stable historical fact (e.g. "first crewed flight beyond LEO since Apollo 17").
- Every fixture passes the LLM validity judge (0/50 unsupported); `rq2_sim_acc` is a clean 1.00.
- `e2e_acc` is 0.909 (10/11) for every prompt version; the one miss (`post2026_031`) is retrieval-channel-limited at `max_uses=4`.
- `search_budget_exhausted` (reframed from the always-0 over-cap flag): most questions answer with searches to spare (0–3 / 20).

### Learnings

The first attempt at the leaderboard was thrown out, and the lessons are more valuable than those numbers were:

1. **A metric is only as trustworthy as its fixtures — validate them semantically.** The first suite verified retrieval with a substring gold-match, which silently admitted **false-positive fixtures**: `rq2_sim_acc` read 0.78 because gold `32` matched a page number ("p. 32") and gold `Arsenal` matched the *2006* final ("Barcelona ... and Arsenal") — the model was actually right both times. Replacing the substring check with an **LLM fixture-validity judge** ("do these snippets support the gold for *this* question?") flagged 11/58 fixtures, surfaced a gold **factual error** (`post2026_021`: Wikipedia says New Zealand won, not India), and lifted `rq2_sim_acc` to a true **1.00**. Use-of-evidence was never the model's problem; the eval was understating it.
2. **Don't read signal from a small-n single run.** On the first suite, `e2e_acc` bounced 0.73 → 0.82 → 0.73 across three prompts — entirely one borderline question (`post2026_031`) flipping on model/Wikipedia nondeterminism. At n=11 a single flip is ±0.09. Conclusion: multiple seeds (or larger n) before trusting a delta.
3. **A metric that can't move tells you nothing.** `max_search_lim_hit` (the model attempted to exceed the stated cap) was structurally always 0 — we tell the model the cap and it obeys. Reframed to **`search_budget_exhausted`** (used all `max_uses` searches), it became informative.
4. **The prompt wasn't the lever; the eval was.** Across v0/v1/v2 (and a `max_uses=10` ablation) e2e never budged off 0.909 — the minimal v0 matched the elaborate versions, and the only gains came from *eval* fixes (rerouting live-unsolvable bridges lifted e2e 0.73 → 0.91). More budget reshuffled the one noisy borderline question rather than raising accuracy. Lesson: at this eval's resolution the model's trained search behavior already saturates the prompt's contribution; spend effort on eval power (more n, seeds, harder-but-reachable questions) before more prompt text.

So the recurring move was to fix the *eval*, not the prompt.

#### Eval-quality revision

The substring gold check was replaced with the validity judge ([`triage/judge_fixtures.py`](triage/judge_fixtures.py)). Of the 11 fixtures it flagged — beyond the two known false positives, mostly **broken bridge chains** (the hop2 attribute present but never the bridging fact, e.g. "Arsenal is in Islington" without "Arsenal lost the 2026 final") — each was re-captured with a wider query net and re-judged, recovering what it could and quarantining the rest ([`triage/recapture_invalid.py`](triage/recapture_invalid.py), [`triage/apply_quarantine.py`](triage/apply_quarantine.py)):

- **Recovered (3):** `bridge006`, `bridge024`, `post2026_038`.
- **Quarantined (8):** `post2026_014/016/021/026`, `bridge004/017/026`, `post2026mh_002` (`021` was the factual error).
- `bridge014` re-routed `multi`→`multi_sim` (its bridge entity isn't discoverable from hop1 live).

The validity judge now passes 0/50, and the leaderboard above is the clean restart. The judge has some run-to-run variance on borderline fixtures, so a future hardening is a majority vote and wiring it into the build as a standing gate; the remaining open frontier is `multi_hop_acc` (0.60) on genuinely hard bridges.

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
