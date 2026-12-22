# #240 ablation harness

This is the harness behind `../240-agent-text-audit.md`, which has the scorecards for all three rounds.

- `results.json` has per-run scores for rounds 2 (Devin, void) and 3 (Opus).
- Round 1's per-run file, the round-3 judge output and the run transcripts were lost when the scratch folder was cleaned up. The summaries in the audit doc and on #240 are what remains.
- `make_rep.sh`, `run_one.sh` and `check.T2` were rebuilt from their round-2 and round-3 versions.

## Rerun

Copy this folder somewhere outside the repo, so no parent `CLAUDE.md` leaks in.

```bash
export EVAL_DIR=<that copy> REPO=<k0ntrol checkout>
mkdir -p "$EVAL_DIR/runs" "$EVAL_DIR/out"
# key.json (round 1), key2.json, key3.json:
#   [{"id": "w<hex>", "task": "T1|T2", "cond": "A|B|C|O|N", "rep": 1}, ...]
./make_rep.sh T1 A <id>      # A/B/C. For O/N use make_rep2.sh (see below).
./t2_fix.sh <id>             # T2 replicates only: gate script + HOME isolation
./run_one.sh <id>            # Sonnet. run_opus.sh and run_devin.sh are the other rounds.
ROUND=<""|2|3> POOL=1 python3 grade.py
ROUND=<""|2|3> python3 judge.py
```

- **N text:** `make_rep2.sh` pins it to a tree id. That is this PR's agent text without `.agents/hooks.json`. Point `NEW_TREE` at the PR commit, or at `git write-tree` of the text you want to test.
- **On a laptop:** run at most 2 replicates at a time, with `PYTEST_XDIST_AUTO_NUM_WORKERS=2`.
