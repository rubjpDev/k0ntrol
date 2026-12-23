# Modes and commands are named after what they do

From 0.1.2, the REPL's modes and commands are `codebase-info` (was `chat` and `/ask`), `product-research` (was `/research`, and not a mode), `story-refinement` (was `plan` and `/plan`) and `implement`, with `/triage` unchanged. The CHATTY agent becomes CODEBASE-INFO, its config key becomes `agents.codebase-info`, and the Q&A definition becomes **Story refinement**. We chose this because the old names did not say what they do: `chat` answers questions about the codebase, and "Q&A" hid that the rounds define new work. Behaviour does not change.

The rules:

- **Old commands stay as unlisted aliases.** `/ask`, `/research` and `/plan` work, but help and completion do not show them.
- **The old config key is converted, not refused.** Each config file's `agents.chatty` is read as `agents.codebase-info` before the merge over the defaults, and the new key wins when a file has both.
- **Stored names do not change.** Run kinds stay `plan` and `research` in state, checkpoints, events and traces, and the decision type stays `Q&A` in ticket bodies. Messages name the command through one kind-to-command lookup.

## Considered Options

- Refuse `agents.chatty` with a message, as 0.1.0 did for `spec`, `tester` and `coder`: rejected, because setup itself wrote the key to user configs, so k0 would stop starting after an upgrade.
- Rename the run kinds too: rejected, because paused runs could no longer resume.
- Rename the `Q&A` decision type: rejected, because existing Map tickets store it, and an unknown type falls back to a human decision.

## Consequences

- This amends ADR 0012, which fixes the old command names and the `chatty` config key. The rest of 0012 stands.
- Past events are not rewritten, so `/klog` lists old `chatty` spend separately from `codebase-info`.
- The review gate keeps its `plan` answer, "Send back to planning".
