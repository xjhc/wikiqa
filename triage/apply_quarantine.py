#!/usr/bin/env python3
"""Apply the eval-quality revision: quarantine condemned rows, re-route one.

- 8 rows whose fixtures the validity judge condemned (and recapture could not
  recover) leave their sets for quarantine.jsonl, with a reason.
- post2026_021 is a gold factual error (Wikipedia: New Zealand won the final).
- bridge2026_014 is re-routed multi -> multi_sim: its bridge entity (the
  flagbearer) is never discoverable from hop1 snippets live (recall=False across
  v0-v2), but its fixture is valid, so it survives as simulated-only.
- Quarantined fixtures are dropped from fixtures_sim.json.
- decisions.jsonl updated.
"""
import json
from pathlib import Path

TODAY = "2026-06-12"; MODEL = "claude-sonnet-4-6"

QUAR = {
    "post2026_021": "factual error: Wikipedia states New Zealand won the 2026 T20 World Cup final; gold (India defeated New Zealand) is contradicted",
    "post2026_016": "answer (32 summits as of May 2026) never stated in snippets — only stale counts (24/2019, 28/2023); gold '32' matched a page number",
    "post2026_026": "answer (team PSG defeated) never stated in 2026-final snippets; gold 'Arsenal' matched the 2006 final (Barcelona v Arsenal)",
    "post2026_014": "2026 IPL champion never named in snippets (described only as the 19th edition)",
    "bridge2026_004": "2026 Daytona 500 pole-sitter never named in snippets; bridge chain unestablishable live or via capture",
    "bridge2026_017": "2026 Daytona 500 winner / fielding team never named in snippets; bridge chain unestablishable",
    "bridge2026_026": "Avi Lewis's broadcasting career-start not stated in snippets (described as filmmaker/journalist/activist)",
    "post2026mh_002": "Tyler Reddick's birth state never stated in snippets (only birth date)",
}
REROUTE = {"bridge2026_014": "post2026_multi_sim"}
REROUTE_REASON = "re-routed multi->multi_sim: bridge entity (Norway flagbearer) not discoverable from hop1 snippets live (recall=False v0-v2); fixture valid -> simulated-only"

FILES = {
    "post2026_single": "sets/post2026_single_hop.jsonl",
    "post2026_multi": "sets/post2026_multi_hop.jsonl",
    "post2026_single_sim": "sets/post2026_single_sim.jsonl",
    "post2026_multi_sim": "sets/post2026_multi_sim.jsonl",
    "disproved": "sets/disproved_facts.jsonl",
}

# collect all current rows by qid + which file
rows, where = {}, {}
for es, path in FILES.items():
    for r in (json.loads(l) for l in open(path) if l.strip()):
        rows[r["qid"]] = r; where[r["qid"]] = es

# build quarantine rows
quar_rows = []
for qid, reason in QUAR.items():
    r = dict(rows[qid]); r.pop("split", None)
    r["quarantine_reason"] = reason
    r["verified"] = TODAY; r["agent_model_at_verification"] = MODEL
    quar_rows.append(r)

# reroute bridge014
reroute_rows = {}
for qid, target in REROUTE.items():
    r = dict(rows[qid]); r.pop("split", None)
    r["level"] = "multi"
    r["reroute_note"] = REROUTE_REASON
    r["verified"] = TODAY; r["agent_model_at_verification"] = MODEL
    reroute_rows.setdefault(target, []).append(r)

moved = set(QUAR) | set(REROUTE)

# rewrite each set file without moved qids, plus reroute additions
for es, path in FILES.items():
    kept = [r for r in (json.loads(l) for l in open(path) if l.strip()) if r["qid"] not in moved]
    kept += reroute_rows.get(es, [])
    kept.sort(key=lambda r: r["qid"])
    with open(path, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# append to quarantine.jsonl
qpath = "sets/quarantine.jsonl"
existing_q = [json.loads(l) for l in open(qpath) if l.strip()]
existing_q += quar_rows
existing_q.sort(key=lambda r: r["qid"])
with open(qpath, "w") as f:
    for r in existing_q:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# drop quarantined fixtures (keep reroute + fixed)
fix = json.loads(Path("sets/fixtures_sim.json").read_text())
for qid in QUAR:
    fix.pop(qid, None)
Path("sets/fixtures_sim.json").write_text(json.dumps(fix, indent=2, ensure_ascii=False) + "\n")

# update decisions.jsonl
dec = {json.loads(l)["qid"]: json.loads(l) for l in open("sets/decisions.jsonl")}
for qid, reason in QUAR.items():
    dec[qid] = {"qid": qid, "eval_set": "quarantine", "reason": reason}
for qid, target in REROUTE.items():
    dec[qid] = {"qid": qid, "eval_set": target, "reason": REROUTE_REASON}
with open("sets/decisions.jsonl", "w") as f:
    for qid in sorted(dec):
        f.write(json.dumps(dec[qid], ensure_ascii=False) + "\n")

# report
print("quarantined:", sorted(QUAR))
print("rerouted:", REROUTE)
for es, path in FILES.items():
    n = sum(1 for _ in open(path))
    print(f"  {es:22} {n}")
print(f"  quarantine             {sum(1 for _ in open(qpath))}")
print(f"  fixtures               {len(fix)}")
