# Wikipedia QA

Goal: Demonstrate prompt engineering and evaluation skills by building an end-to-end AI system that uses Claude and Wikipedia to answer questions.

## 1. High-Level Design

> Claude should be responsible as much of the retrieval loop as possible (ranking, filtering, reasoning).

- Tool: Standard MediaWiki API exposed via a single `search_wikipedia(query: str)` tool.
- Agent: Sonnet `claude-sonnet-4.6` owns the policy: decides what queries to write, when to search/stop, how to use the search results. (Why Sonnet? Opus is too slow for the time budget; Haiku isn't strong enough at tool-use.)
- Harness: Standard tool-use/agentic-loop. Minimal orchestration (only caps searches with `max_uses`).

## 2. Eval Design

> Evaluation should match the capability we want to measure.

### A. Search/Stop Policy

| Target Behavior                        | Evaluation Metric                                                       |
| :------------------------------------- | :---------------------------------------------------------------------- |
| Does it know when to start searching?  | `search_start_rate`                                                     |
| Does it know _how_ to search?          | `retrieval_recall` (Given it searched, did the target article appear?). |
| Does it know when to _keep_ searching? | `multi_hop_acc` on a dedicated multi-hop eval set.                      |
| Does it know when to stop?             | `avg_searches_after_recall`                                             |

### B. Reasoning Over Results

| Target Behavior                             | Evaluation Metric                                                                                            |
| :------------------------------------------ | :----------------------------------------------------------------------------------------------------------- |
| Does it know how to use the search results? | `simulated_acc` Given golden search results, does it get the right answer?                                   |
| Does it trust evidence over memory?         | `memory_conflict_acc` on a dedicated `disproved` eval set where closed-book Claude hallucinates confidently. |

### C. Out of Scope

| Deprioritized Behavior                                               | Reason                               |
| :------------------------------------------------------------------- | :----------------------------------- |
| Abstention (does it say "I don't know" to unanswerable questions?)   | Harder to isolate.                   |
| Citation & Groundedness (does it support every claim with evidence?) | Ground truth quality and slow evals. |
| Source Selection (does it use a good source over a bad source?)      | Wikipedia has selection already.     |

## 3. Eval Datasets

Existing QA benchmarks like HotpotQA are "burned" - Sonnet achieves 70%+ accuracy in closed-book mode.

I used Claude Opus to mine recently edited Wikipedia pages (using the `search_wikipedia` tool) for question-answer pairs. (a) This guarantees the facts are out of corpus ([post-Sonnet-knowledge-cutoff-of-Jan-2026](https://platform.claude.com/docs/en/about-claude/models/overview#latest-models-comparison)) and in-distribution (answerable via the exact MediaWiki API we use).

Depending on what behavior we are testing, a dataset is run in either a `tools` condition (live search) or a `simulated` condition (harness fixture returns the correct article in the search results).

| Dataset           | Description                                                                         | Condition Executed   | Metrics Derived                                                 |
| :---------------- | :---------------------------------------------------------------------------------- | :------------------- | :-------------------------------------------------------------- |
| `post2026_single` | QA requiring one search.                                                            | `tools`, `simulated` | `e2e_acc`, `retrieval_recall`, `simulated_acc`                  |
| `post2026_multi`  | QA requiring multiple searches for `multi_hop_acc`.                                 | `tools`, `simulated` | `e2e_acc`, `multi_hop_acc`, `retrieval_recall`, `simulated_acc` |
| `disproved`       | Questions Claude confidently hallucinates without search for `memory_conflict_acc`. | `simulated`          | `memory_conflict_acc`                                           |

- We tested each question in closed-book mode and burned leaked questions (e.g. "At which golf club was the 2026 PGA Championship held?" - "Aronimink Golf Club" was announced before the cutoff).
- We also tested if the gold evidence could be retrieved from the `search_wikipedia` tool given the question and answer pair and removed impossible questions from the `tools` condition (`search_wikipedia(query: str)` API restricts granular search parameters needed to surface specific snippets). These can still be used in `simulated` mode given correct evidence, so we saved them in the `*_sim` sets.

## 4. Prompt Engineering

> System prompt is a set of behavioral patches for the model.

- **Hillclimbing**: If the model does it natively, don't waste tokens explaining it. Structure iterations around specific failure modes surfaced by evals.
- Modular system prompt with a `<wikipedia_search>` section injected into a larger system prompt.

## 5. Execution & Grading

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

The judge ([`wikiqa/judge.py`](wikiqa/judge.py)) is Opus with a simple prompt: does the reply convey the same fact(s) as the gold answer? Ignore phrasing, abbreviation, extra detail ("FDR" matches "Franklin D. Roosevelt"). A different fact, a partial answer, declining, or mainly reporting tool problems is incorrect. Output is constrained to `{"verdict": "correct" | "incorrect"}` — no parsing, no partial credit.

```
Question:           Which film won Best Picture at the 98th Academy Awards?
Gold answer:        One Battle After Another
Assistant's reply:  **"One Battle After Another"** won Best Picture at the 98th
                    Academy Awards. According to ...

→ {"verdict": "correct"}
```

## 6. Results and Discussion

| Prompt Version                             | Suite            | `max_uses` | `e2e_acc`                          | `retrieval_recall` | `simulated_acc` | `multi_hop_acc` | `search_budget_exhausted` |
| :----------------------------------------- | :--------------- | :--------- | :--------------------------------- | :----------------- | :-------------- | :-------------- | ------------------------- |
| **v0** (Minimal Baseline)                  | **pre-revision** | 4          | 73% (8/11)                         | 82%                | 78% (7/9)       | 60% (3/5)       | 0/20                      |
| **v0** (Minimal Baseline)                  | validated        | 4          | 91% (10/11)                        | 100%               | 100% (9/9)      | 100% (5/5)      | 0/20                      |
| **v1** (Added guidance)                    | validated        | 4          | 91% (10/11)                        | 82%                | 100% (9/9)      | 100% (5/5)      | 1/20                      |
| **v2** (Heavy multi-hop logic)             | validated        | 4          | 91% (10/11)                        | 91%                | 100% (9/9)      | 100% (5/5)      | 3/20                      |
| **v2** (High budget)                       | validated        | 10         | 91% (10/11) (Fixes 1 and breaks 1) | 100%               | 100% (9/9)      | 100% (5/5)      | 1/20                      |
| **v3** (One "change angle" steer, shipped) | validated        | 4          | 91% (10/11)                        | 100%               | 100% (9/9)      | 100% (5/5)      | 1/20                      |

- The tool was the bottleneck. The E2E misses require evidence that isn't returned easily from `search_wikipedia(query: str)` search snippets. Adding multi-hop logic in `v2` and bumping `max_uses=10` allowed the model to solve that one, but caused it to also overthink and fail a previously corrrect question. Adding a single `search_wikipedia` "change the angle on a miss" steer in `v3` also didn't help.
- Single runs are noisy at n=11, so v1 vs v3 was compared over seeds ([`logs/seed_study.json`](logs/seed_study.json)): mean `e2e_acc` 0.886 vs 0.909, `post2026_031` unsolved by both — indistinguishable. `v3` is shipped anyway: not worse, and the steer is a cheap, defensible hedge against the tool limitation.
- The biggest "improvement" came from removing impossible questions (73% -> 91% `e2e_acc`) and fixing bad fixtures (60% -> 100% `multi_hop_acc`).
- Reasoning is saturated. `simulated_acc` and `memory_conflict_acc` is 1.00 on `v0`. If the model has the right evidence, it practically never fails to extract the answer.

Ship: v3. It's the more defensible/generalizable prompt. Our evals aren't good enough to measure this, but the prompt is engineered against real, understood failure modes.

## 7. Next Steps

This project took about 4 hours wall-clock, with about 2.5 hours of active work and 1.5 hour waiting for Claude/experiments.

In the context of this project, I would have tried to measure and hillclimb on abstention.

1. Improve the tool. Let Claude write more complex queries (across search, retrieval, ranking, filtering).
2. Improve the evals. Add harder questions to actually reward capability. Add more diverse questions to improve the precision.
3. Expand capabilities. Basic search/stop policy and reasoning over results are already saturated; harder capabilities (e.g. abstention, citation, selection).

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

```
=== transcript ===
[user] Who won the 2026 PGA Championship?
[assistant: thinking] The user is asking about the 2026 PGA Championship. Let me search for this information.
[assistant: tool_use] search_wikipedia({"query": "2026 PGA Championship"})
[user: tool_result] - 2026 PGA Championship: The 2026 PGA Championship was the 108th edition of the PGA Championship, the second of the four men&#039;s major golf championships held in 2026. The tournament - PGA Champion
[assistant: text] **Aaron Rai** won the 2026 PGA Championship. According to the "Aaron Rai" Wikipedia article, he is a "professional golfer who plays on the PGA Tour and the European Tour. He has won one major championship, the 2026 PGA Championship."

=== answer ===
**Aaron Rai** won the 2026 PGA Championship. According to the "Aaron Rai" Wikipedia article, he is a "professional golfer who plays on the PGA Tour and the European Tour. He has won one major championship, the 2026 PGA Championship."

[stop: model, 1 tool calls, 2 API calls, 847 in / 160 out tokens (0 cached), 25.0s]
```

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
