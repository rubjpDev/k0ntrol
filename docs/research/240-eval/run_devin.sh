#!/usr/bin/env bash
# usage: run_devin.sh <id>  — one fresh headless Devin session in runs/<id>
E="${EVAL_DIR:?set EVAL_DIR to a scratch copy of this folder}"
id=$1
task=$(python3 -c "import json;print(next(r['task'] for r in json.load(open('$E/key2.json')) if r['id']=='$id'))")
d="$E/runs/$id"
cd "$d" || exit 1
env -i HOME="$HOME" PATH="$PATH" TERM=xterm-256color UV_CACHE_DIR="$d/.uv-cache" \
  timeout 2700 devin --model swe-2-flash-high --sandbox --respect-workspace-trust false \
  --export "$E/out/$id.devin.jsonl" -p "$(cat "$E/tasks/$task.md")" > "$E/out/$id.devin.out" 2>&1
echo "$id exit=$?" >> "$E/out/done2.log"
