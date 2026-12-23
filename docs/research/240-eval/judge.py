"""Blinded judge: Opus scores shuffled, relabelled diffs 0-2. Writes out/judge.json.

Diffs carry no ids, branch names, SHAs, transcripts or notes; only src/ and tests/ hunks.
"""

import json
import random
import re
import subprocess
from pathlib import Path

E = Path(__file__).resolve().parent
import os
ROUND = os.environ.get("ROUND", "")
KEY = json.loads((E / f"key{ROUND}.json").read_text())
JUDGE_DIR = E / "judge"  # neutral cwd: no CLAUDE.md, no skills
JUDGE_DIR.mkdir(exist_ok=True)

RUBRIC = """Score each diff 0, 1 or 2:
2 = fully meets every acceptance criterion, idiomatic for the codebase, tests cover the behaviour, no unrelated changes.
1 = works for the main case but misses a criterion, has a design or readability problem, weak tests, or unrelated changes.
0 = does not solve the task, is broken, or is mostly unrelated.
Judge only what the diff shows. Diffs are independent submissions in random order."""


def code_only(diff: str) -> str:
    keep, files = [], re.split(r"(?=^diff --git )", diff, flags=re.M)
    for f in files:
        if re.match(r"diff --git a/(src|tests)/", f):
            keep.append(f)
    return "".join(keep) or "(empty diff)"


def judge(task: str) -> dict:
    reps = [r for r in KEY if r["task"] == task]
    random.shuffle(reps)
    labels = {f"S{i + 1}": r["id"] for i, r in enumerate(reps)}
    parts = [f"## Task\n\n{(E / 'tasks' / f'{task}.md').read_text().split('---')[0]}\n## Rubric\n\n{RUBRIC}\n"]
    for label, rid in labels.items():
        parts.append(f"\n## Submission {label}\n\n```diff\n{code_only((E / 'out' / f'{rid}.diff').read_text())}\n```\n")
    parts.append('\nReply with only a JSON object: {"S1": {"score": 0|1|2, "reason": "<one sentence>"}, ...} '
                 "covering every submission.")
    prompt = "".join(parts)
    (JUDGE_DIR / f"{task}{ROUND}-prompt.md").write_text(prompt)
    res = subprocess.run(
        ["claude", "-p", "--model", "opus", "--setting-sources", "project", "--output-format", "json",
         "--disallowedTools", "Bash", "Read", "Edit", "Write", "Glob", "Grep", "WebFetch", "WebSearch", "Agent",
         "Skill"],
        input=prompt, cwd=JUDGE_DIR, capture_output=True, text=True, timeout=1800,
    )
    result = json.loads(res.stdout)
    text = result["result"]
    scores = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return {labels[k]: v for k, v in scores.items()} | {"_cost": result.get("total_cost_usd")}


if __name__ == "__main__":
    out = {t: judge(t) for t in ("T1", "T2")}
    (E / "out" / f"judge{ROUND}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
