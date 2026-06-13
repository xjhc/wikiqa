#!/usr/bin/env python3
"""Multi-seed v1-vs-v3 study (no tracker writes).

This suite is noise-dominated at n=11, so a single run can't distinguish prompts.
Run v1 and v3 across several seeds and report mean e2e + how often each solves
post2026_031 (the channel-limited question the v3 steer targets).
"""
import json
import re
import subprocess
from pathlib import Path

AGENT = Path("wikiqa/agent.py")
BLOCK = re.compile(
    r'PROMPT_ID = \d+\nSEARCH_SECTION_VERSION = "[^"]*"\nSEARCH_SECTION = """.*?"""\n',
    re.DOTALL,
)
V1 = BLOCK.search(Path("/tmp/agent_v1.py").read_text()).group(0)
V3 = BLOCK.search(Path("/tmp/agent_v3.py").read_text()).group(0)
BASE = Path("/tmp/agent_v3.py").read_text()  # has current code; we sub the block

SEEDS = [0, 1, 2, 3]


def set_version(block):
    AGENT.write_text(BLOCK.sub(lambda m: block, BASE, count=1))


def e2e_and_031(path):
    rows = [json.loads(l) for l in open(path)]
    tools = [r for r in rows if r["condition"] == "tools"]
    e2e = sum(r["verdict"] == "correct" for r in tools) / len(tools)
    q31 = next((r["verdict"] for r in tools if r["qid"] == "post2026_031"), "n/a")
    return round(e2e, 3), q31


results = {"v1": [], "v3": []}
for ver, block in (("v1", V1), ("v3", V3)):
    set_version(block)
    for s in SEEDS:
        out = f"logs/ss_{ver}_s{s}.jsonl"
        subprocess.run(
            ["python3", "run_eval.py", "--seed", str(s), "--no-tracker", "--out", out],
            capture_output=True, text=True,
        )
        e2e, q31 = e2e_and_031(out)
        results[ver].append({"seed": s, "e2e": e2e, "post2026_031": q31})
        print(f"{ver} seed {s}: e2e={e2e}  031={q31}", flush=True)

set_version(V1)  # restore working prompt
Path("logs/seed_study.json").write_text(json.dumps(results, indent=2) + "\n")
for ver in ("v1", "v3"):
    rs = results[ver]
    mean = round(sum(r["e2e"] for r in rs) / len(rs), 3)
    soln = sum(r["post2026_031"] == "correct" for r in rs)
    print(f"\n{ver}: mean e2e={mean} over {len(rs)} seeds | 031 solved {soln}/{len(rs)}")
print("\nrestored agent.py to v1")
