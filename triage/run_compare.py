#!/usr/bin/env python3
"""Run v0/v1/v2 (+ a v2 budget ablation) on the current suite, sequentially.

Each version needs its own agent.py (the agent reads module globals in a fresh
subprocess), so we swap the SEARCH_SECTION block, run `python run_eval.py`, and
restore v1 at the end. Avoids mislabeling: prints a run_id -> (version, max_uses)
map read from tracker.csv after each run.
"""
import re
import subprocess
from pathlib import Path

AGENT = Path("wikiqa/agent.py")
BLOCK = re.compile(
    r'PROMPT_ID = \d+\nSEARCH_SECTION_VERSION = "[^"]*"\nSEARCH_SECTION = """.*?"""\n',
    re.DOTALL,
)

V0_BODY = '\\\n<wikipedia_search>\nUse the search_wikipedia tool to answer factual questions.\n</wikipedia_search>\n'


def body_of(path):
    s = Path(path).read_text()
    return BLOCK.search(s).group(0)  # full block


# full blocks for v1 and v2 (captured pre-run), and a synthesized v0 block
V1_BLOCK = body_of("/tmp/agent_v1.py")
V2_BLOCK = body_of("/tmp/agent_v2.py")
V0_BLOCK = f'PROMPT_ID = 0\nSEARCH_SECTION_VERSION = "wikipedia-search-v0"\nSEARCH_SECTION = """{V0_BODY}"""\n'

BASE = AGENT.read_text()  # current (v2) — has the correct current code


def write_version(block):
    AGENT.write_text(BLOCK.sub(lambda m: block, BASE, count=1))


def last_tracker_row():
    rows = Path("logs/tracker.csv").read_text().splitlines()
    return rows[-1]


RUNS = [
    ("v2", V2_BLOCK, 4),
    ("v1", V1_BLOCK, 4),
    ("v0", V0_BLOCK, 4),
    ("v2", V2_BLOCK, 10),  # budget ablation
]

for label, block, max_uses in RUNS:
    write_version(block)
    print(f"\n===== running {label} @ max_uses={max_uses} =====", flush=True)
    cmd = ["python3", "run_eval.py", "--max-uses", str(max_uses)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    # echo the named-metrics block
    grab = False
    for line in out.stdout.splitlines():
        if "named metrics" in line:
            grab = True
        if grab and line.strip():
            print("   " + line)
        if grab and line.strip().startswith("avg_tool_calls"):
            grab = False
    print("   tracker:", last_tracker_row())

# restore v1 as the working prompt
write_version(V1_BLOCK)
print("\nrestored agent.py to v1")
