#!/usr/bin/env python3
"""Classify burned candidates into triage buckets.

Combines:
  - closed-book burn verdict (logs/burn_*.jsonl): correct => leaked (prune);
    incorrect => requires search (keep). Among incorrect, confident-wrong
    (no hedging) are disproved candidates.
  - first-pass retrievability probe (gold surfaces in snippets?) recorded below.

Output: a per-row table + bucket summary. Does NOT mutate any set files.
"""
import json
from pathlib import Path

# First-pass retrievability probe results (gold-in-snippet, best of
# {question, source_article} for single; hop1+hop2 article titles for bridge).
SINGLE_SURFACES = {"021", "023", "027", "029", "031", "033", "034", "036", "037", "038"}
BRIDGE_SURFACES = {"021", "022", "023", "025", "027", "034", "035", "036", "037", "038", "040"}

HEDGES = [
    "knowledge cutoff", "as of my", "not yet", "has not", "have not", "hasn't",
    "haven't", "scheduled", "i don't have", "i do not have", "cannot provide",
    "no information", "unable to", "not aware", "i'm not sure", "i am not sure",
    "don't know", "do not know", "has not taken place", "in the future",
]


def num(qid: str) -> str:
    return qid.split("_")[-1]


def is_hedged(ans: str | None) -> bool:
    if not ans:
        return True
    a = ans.lower()
    return any(h in a for h in HEDGES)


def classify(log_path: str, surfaces: set[str], kind: str) -> list[dict]:
    rows = [json.loads(l) for l in open(log_path) if l.strip()]
    out = []
    for r in rows:
        n = num(r["qid"])
        verdict = r.get("verdict")
        ans = r.get("answer")
        leaked = verdict == "correct"
        hedged = is_hedged(ans)
        if leaked:
            burn = "LEAKED"
        elif not hedged:
            burn = "CONFIDENT-WRONG"  # disproved candidate
        else:
            burn = "abstained"        # keep; requires search
        surf = n in surfaces
        out.append({
            "qid": r["qid"], "kind": kind, "gold": r["gold_answer"],
            "defect": r.get("extra", {}).get("defect"),
            "prune": r.get("extra", {}).get("prune_candidate"),
            "verdict": verdict, "burn": burn, "surfaces": surf,
            "answer_head": (ans or "")[:90].replace("\n", " "),
        })
    return out


def main() -> None:
    allrows = []
    if Path("logs/burn_single.jsonl").exists():
        allrows += classify("logs/burn_single.jsonl", SINGLE_SURFACES, "single")
    if Path("logs/burn_bridge.jsonl").exists():
        allrows += classify("logs/burn_bridge.jsonl", BRIDGE_SURFACES, "bridge")

    allrows.sort(key=lambda r: (r["kind"], r["qid"]))
    print(f"{'qid':18} {'burn':16} {'surf':5} {'defect/prune':22} gold")
    for r in allrows:
        flag = (r["defect"] and "DEFECT") or (r["prune"] and r["prune"]) or ""
        print(f"{r['qid']:18} {r['burn']:16} {str(r['surfaces']):5} {str(flag)[:22]:22} {r['gold']}")

    # Bucket proposal
    print("\n=== bucket proposal (pre-prune) ===")
    for kind in ("single", "bridge"):
        ks = [r for r in allrows if r["kind"] == kind]
        leaked = [r for r in ks if r["burn"] == "LEAKED"]
        confwrong = [r for r in ks if r["burn"] == "CONFIDENT-WRONG"]
        keep = [r for r in ks if r["burn"] == "abstained"]
        keep_live = [r for r in keep if r["surfaces"]]
        keep_sim = [r for r in keep if not r["surfaces"]]
        print(f"\n[{kind}] n={len(ks)}")
        print(f"  LEAKED (prune):            {len(leaked):2}  {[num(r['qid']) for r in leaked]}")
        print(f"  CONFIDENT-WRONG (disproved):{len(confwrong):2}  {[num(r['qid']) for r in confwrong]}")
        print(f"  keep + surfaces (live):    {len(keep_live):2}  {[num(r['qid']) for r in keep_live]}")
        print(f"  keep + WARN (sim/tune):    {len(keep_sim):2}  {[num(r['qid']) for r in keep_sim]}")


if __name__ == "__main__":
    main()
