#!/usr/bin/env bash
# usage: make_rep2.sh <T1|T2> <O|N> <id>
# Builds a history-free repo: task-base code + the condition's agent text.
set -euo pipefail
E="${EVAL_DIR:?set EVAL_DIR to a scratch copy of this folder}"
REPO="${REPO:?set REPO to the k0ntrol checkout}"
TEXT_REV=e4ee34a; NEW_TREE=5aab04efaa6170f91c77cd5342367c03341b536e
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
  O) git -C "$REPO" archive "$TEXT_REV" AGENTS.md .agents .claude/agents .devin docs/agents GLOSSARY.md docs/adr docs/research skills-lock.json | tar -x
     ln -s ../.agents/skills .claude/skills ;;
  N) git -C "$REPO" archive "$NEW_TREE" AGENTS.md .agents .claude/agents .devin docs/agents GLOSSARY.md docs/adr docs/research skills-lock.json | tar -x
     rm docs/research/240-agent-text-audit.md
     ln -s ../.agents/skills .claude/skills ;;
esac
ln -sf AGENTS.md CLAUDE.md
git init -q -b develop
git add -A
git -c user.name=eval -c user.email=eval@localhost commit -qm "base"
uv sync -q
