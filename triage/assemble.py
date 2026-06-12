#!/usr/bin/env python3
"""Reroute ALL candidate rows (001-040 single + bridge) from burn + tune triage.

Rules (steer):
  degenerate bridge (029/030)              -> dropped
  semantic defect (hand-curated)           -> quarantine (original reason)
  curated confident-wrong                  -> disproved (simulated)
  leaked (burn verdict == correct)         -> dropped (answerable from memory)
  gold surfaces via a GOLD-FREE query      -> live  (post2026_single / post2026_multi)
  gold surfaces ONLY via GOLD-BEARING qry  -> sim   (sim-only; not productionizable live)
  gold never surfaces                      -> quarantine
Then: cluster cap of 2 per (set, hop2_article|source_article) to bound
correlated retrieval; extras -> dropped.

Sets are rebuilt FRESH. Separate authored qids (mh_002/mh_003 multi_sim,
mh_005 disproved) are preserved verbatim. Emits sets/decisions.jsonl
(qid -> eval_set + reason).
"""
import json
from collections import defaultdict
from pathlib import Path

TODAY = "2026-06-12"
MODEL = "claude-sonnet-4-6"
BK = "/tmp/sets_backup"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def by_qid(rs):
    return {r["qid"]: r for r in rs}


cand = {**by_qid(load("sets/candidates/post2026_samples.jsonl")),
        **by_qid(load("sets/candidates/post2026_bridge_samples.jsonl"))}
burn = {**by_qid(load("logs/burn_single.jsonl")),
        **by_qid(load("logs/burn_bridge.jsonl"))}
tune = json.load(open("logs/tune.json"))

bk_disproved = by_qid(load(f"{BK}/disproved_facts.jsonl"))
bk_quar = by_qid(load(f"{BK}/quarantine.jsonl"))
bk_multisim = by_qid(load(f"{BK}/post2026_multi_sim.jsonl"))

DEGENERATE = {"bridge2026_029", "bridge2026_030"}
SEMANTIC_QUAR = {"post2026_004", "post2026_010", "post2026_015"}
DISPROVED_KEEP = {"post2026_017", "post2026_020", "bridge2026_007"}   # committed, in pools
DISPROVED_NEW = {"post2026_038", "bridge2026_006"}                    # newly mined
PRESERVE_MULTISIM = {"post2026mh_002", "post2026mh_003"}             # authored, not in pools
PRESERVE_DISPROVED = {"post2026mh_005"}
CONFLICT_NOTE = {
    "post2026_038": 'closed-book confidently answered "Michael Jordan"',
    "bridge2026_006": 'closed-book confidently answered "Sean Baker" / NYU Tisch',
}


def single_hits(tu):
    free = next((t["q"] for t in tu["tried"][:2] if t["gold_in_snip"]), None)
    bearing = tu["tried"][2]["q"] if len(tu["tried"]) > 2 and tu["tried"][2]["gold_in_snip"] else None
    return free, bearing


def bridge_hits(tu):
    free = next((t["q"] for t in tu["tried2"][:2] if t["gold_in_snip"]), None)
    bearing = tu["tried2"][2]["q"] if len(tu["tried2"]) > 2 and tu["tried2"][2]["gold_in_snip"] else None
    return free, bearing


def route(qid):
    """returns (eval_set, reason, query_fields)."""
    is_b = qid.startswith("bridge")
    if qid in DEGENERATE:
        return "dropped", "degenerate bridge (hop1_article == hop2_article)", {}
    if qid in SEMANTIC_QUAR:
        return "quarantine", bk_quar[qid].get("quarantine_reason", "semantic defect"), {}
    if qid in DISPROVED_KEEP or qid in DISPROVED_NEW:
        return "disproved", "confident-wrong closed-book (memory conflict)", {}
    if burn[qid]["verdict"] == "correct":
        return "dropped", "leaked: Sonnet answered correctly closed-book (no search needed)", {}
    tu = tune.get(qid)
    if not tu:
        return "quarantine", "no retrieval data", {}
    if is_b:
        free, bearing = bridge_hits(tu)
        h1 = cand[qid]["hop1_article"]
        if free:
            return "post2026_multi", f"live: gold via gold-free query {free!r}", {"capture_queries": [h1, free]}
        if bearing:
            return "post2026_multi_sim", f"sim-only: gold needs gold-bearing query {bearing!r}", {"capture_queries": [h1, bearing]}
        return "quarantine", "gold never surfaces in snippets (first-pass)", {}
    free, bearing = single_hits(tu)
    if free:
        return "post2026_single", f"live: gold via gold-free query {free!r}", {"snippet_query": free}
    if bearing:
        return "post2026_single_sim", f"sim-only: gold needs gold-bearing query {bearing!r}", {"capture_queries": [bearing]}
    return "quarantine", "gold never surfaces in snippets (first-pass)", {}


# pass 1: route every pool row
decision = {}
for qid in cand:
    es, reason, qf = route(qid)
    decision[qid] = {"qid": qid, "eval_set": es, "reason": reason, "_qf": qf}

# pass 2: cluster cap of 2 per (set, key) on live + sim
for es in ("post2026_single", "post2026_multi", "post2026_single_sim", "post2026_multi_sim"):
    keyf = "hop2_article" if "multi" in es else "source_article"
    groups = defaultdict(list)
    for qid, d in decision.items():
        if d["eval_set"] == es:
            groups[cand[qid].get(keyf, qid)].append(qid)
    for key, qids in groups.items():
        if len(qids) <= 2:
            continue
        for qid in sorted(qids)[2:]:
            decision[qid]["eval_set"] = "dropped"
            decision[qid]["reason"] = f"cluster dup: >2 per {keyf}={key!r} in {es}"

# build row for a destination
def clean(qid):
    return {k: v for k, v in cand[qid].items() if k not in ("defect", "prune_candidate")}


def build_row(qid, d):
    es = d["eval_set"]
    if es == "disproved":
        if qid in bk_disproved:           # committed: keep authoring metadata
            return bk_disproved[qid]
        r = clean(qid)                    # newly mined
        r["qtype"] = "disproved"
        r["level"] = "multi" if qid.startswith("bridge") else "single"
        tu = tune[qid]
        if qid.startswith("bridge"):
            free, bearing = bridge_hits(tu)
            r["capture_queries"] = [cand[qid]["hop1_article"], free or bearing]
        else:
            free, bearing = single_hits(tu)
            r["capture_queries"] = [free or bearing]
        r["closed_book_answer"] = (burn[qid]["answer"] or "")[:400]
        r["conflict_note"] = CONFLICT_NOTE.get(qid, "")
        r["verified"] = TODAY
        r["agent_model_at_verification"] = MODEL
        return r
    if es == "quarantine":
        if qid in bk_quar:
            return bk_quar[qid]
        r = clean(qid)
        r["quarantine_reason"] = d["reason"]
        r["closed_book_answer"] = (burn[qid]["answer"] or "")[:300]
        r["verified"] = TODAY
        r["agent_model_at_verification"] = MODEL
        return r
    # live / sim
    r = clean(qid)
    r.update(d["_qf"])
    if "sim" in es:
        r["level"] = "multi" if qid.startswith("bridge") else "single"
        r["closed_book_answer"] = (burn[qid]["answer"] or "")[:300]
        r["verified"] = TODAY
        r["agent_model_at_verification"] = MODEL
    return r


# collect rows per set (+ preserved separate qids)
sets = defaultdict(list)
for qid, d in decision.items():
    if d["eval_set"] == "dropped":
        continue
    sets[d["eval_set"]].append(build_row(qid, d))
for qid in PRESERVE_MULTISIM:
    sets["post2026_multi_sim"].append(bk_multisim[qid])
    decision[qid] = {"qid": qid, "eval_set": "post2026_multi_sim", "reason": "preserved: authored multi_sim (not in candidate pool)"}
for qid in PRESERVE_DISPROVED:
    sets["disproved"].append(bk_disproved[qid])
    decision[qid] = {"qid": qid, "eval_set": "disproved", "reason": "preserved: authored disproved (not in candidate pool)"}

FILES = {
    "post2026_single": "sets/post2026_single_hop.jsonl",
    "post2026_multi": "sets/post2026_multi_hop.jsonl",
    "post2026_single_sim": "sets/post2026_single_sim.jsonl",
    "post2026_multi_sim": "sets/post2026_multi_sim.jsonl",
    "disproved": "sets/disproved_facts.jsonl",
    "quarantine": "sets/quarantine.jsonl",
}
for es, path in FILES.items():
    rows = sorted(sets.get(es, []), key=lambda r: r["qid"])
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# decisions ledger
with open("sets/decisions.jsonl", "w") as f:
    for qid in sorted(decision):
        d = decision[qid]
        f.write(json.dumps({"qid": qid, "eval_set": d["eval_set"], "reason": d["reason"]}, ensure_ascii=False) + "\n")

# report
counts = defaultdict(int)
for d in decision.values():
    counts[d["eval_set"]] += 1
print("=== final routing (all rows) ===")
for es in ("post2026_single", "post2026_multi", "post2026_single_sim",
           "post2026_multi_sim", "disproved", "quarantine", "dropped"):
    qids = sorted(q for q, d in decision.items() if d["eval_set"] == es)
    print(f"  {es:22} {counts[es]:2}  {[q.replace('post2026_','').replace('bridge2026_','b').replace('post2026mh_','mh') for q in qids]}")
print(f"\n  total routed: {sum(counts.values())}")
