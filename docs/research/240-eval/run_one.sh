#!/usr/bin/env bash
# usage: run_one.sh <id>  — one fresh headless session in runs/<id>
E="${EVAL_DIR:?set EVAL_DIR to a scratch copy of this folder}"
id=$1
task=$(python3 -c "import json,sys;print(next(r['task'] for r in json.load(open('$E/key.json')) if r['id']=='$id'))")
cd "$E/runs/$id" || exit 1
timeout 2700 claude -p "$(cat "$E/tasks/$task.md")" \
  --model sonnet --setting-sources project \
  --permission-mode acceptEdits \
  --allowedTools Read Edit Write Glob Grep Skill Agent Task TodoWrite \
     "Bash(uv:*)" "Bash(git:*)" "Bash(./scripts/check:*)" "Bash(scripts/check:*)" "Bash(ls:*)" "Bash(cat:*)" \
     "Bash(head:*)" "Bash(tail:*)" "Bash(grep:*)" "Bash(rg:*)" "Bash(find:*)" "Bash(wc:*)" "Bash(sed:*)" \
     "Bash(python:*)" "Bash(python3:*)" "Bash(echo:*)" "Bash(diff:*)" "Bash(mkdir:*)" "Bash(pwd)" \
  --disallowedTools WebFetch WebSearch "Bash(gh:*)" "Bash(curl:*)" "Bash(wget:*)" \
  --output-format stream-json --verbose --max-budget-usd 3 \
  > "$E/out/$id.jsonl" 2> "$E/out/$id.err"
echo "$id exit=$?" >> "$E/out/done.log"
