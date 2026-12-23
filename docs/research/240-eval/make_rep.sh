#!/usr/bin/env bash
# usage: make_rep.sh <T1|T2> <A|B|C> <id>
# Builds a history-free repo: task-base code + the condition's agent text.
set -euo pipefail
E="${EVAL_DIR:?set EVAL_DIR to a scratch copy of this folder}"
REPO="${REPO:?set REPO to the k0ntrol checkout}"
TEXT_REV=e4ee34a   # develop HEAD before #240: the "full current" text
case $1 in T1) BASE='d0ce069^1';; T2) BASE='9db3cc3^1';; esac
d="$E/runs/$3"
mkdir "$d"
git -C "$REPO" archive "$BASE" | tar -x -C "$d"
cd "$d"
# Strip every agent-facing text file the base carries, plus the one test that reads them.
for p in AGENTS.md CLAUDE.md .agents .claude/skills .claude/agents .devin docs/agents GLOSSARY.md docs/adr docs/research skills-lock.json tests/test_devin_agents.py; do
  if [ -e "$p" ] || [ -L "$p" ]; then git -C "$REPO" ls-tree -r --name-only "$BASE" -- "$p" >/dev/null; mv "$p" "$E/out/trash-$3-$(echo "$p" | tr / _)"; fi
done
case $2 in
  A) git -C "$REPO" archive "$TEXT_REV" AGENTS.md .agents .claude/agents .devin docs/agents GLOSSARY.md docs/adr docs/research skills-lock.json | tar -x
     ln -s ../.agents/skills .claude/skills ;;
  B) cp "$E/texts/AGENTS.B.md" AGENTS.md
     git -C "$REPO" archive "$TEXT_REV" GLOSSARY.md docs/adr docs/research | tar -x ;;
  C) cp "$E/texts/AGENTS.C.md" AGENTS.md ;;
esac
ln -sf AGENTS.md CLAUDE.md
git init -q -b develop
git add -A
git -c user.name=eval -c user.email=eval@localhost commit -qm "base"
uv sync -q
