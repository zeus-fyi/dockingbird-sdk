---
title: Debugging agents and recovering work
summary: View live logs and transcripts, diagnose silent rate-limit failures and stalled turns, inspect spec.json and container files, extract uncommitted changes before stopping, and troubleshoot coordinator startup.
audience: daily
commands:
  - status
  - inspect config
  - fleet attach
  - fleet agents
  - stop --for-pickup
  - clean
  - sync
  - results
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Debugging agents and recovering work

When an agent stalls, stops with an unexpected status, or hits a provider limit, start with `dockingbird status NAME`. This page explains where live and saved logs live, how to diagnose silent tool failures and stalled screen turns, how to inspect a container's config and files, how to rescue uncommitted changes before stopping or deleting a container, and how to map common guessed commands to the real CLI verbs.

## Where logs and transcripts live

There is no `dockingbird logs` command. Which log you read depends on whether the agent is still running or has already exited.

| What you want | While the agent runs | After the agent ends |
|---|---|---|
| Agent state, context, turn class, and next step | `dockingbird status NAME` (or `dockingbird --json status NAME`) | `dockingbird status` under "Needs your attention" |
| Live container output | `docker logs <container>` (get `<container>` from `dockingbird --json status NAME` or `dockingbird fleet agents`) | `DOCKINGBIRD_HOME/logs/agents/NAME-STAMP.log` (copied automatically on exit) |
| Live stream for a `--no-screen` agent | `dockingbird fleet attach --container ID` | `DOCKINGBIRD_HOME/logs/agents/NAME-STAMP.log` |
| Claude Code, Codex, or Antigravity session transcript | Inside the container under `/tmp/home/.claude/` or `/tmp/home/.codex/` (`docker exec <container> ...`) | Retained in the kept copy until `dockingbird clean NAME` |
| Coordinator daemon log | `DOCKINGBIRD_HOME/logs/coordinator.log` | `DOCKINGBIRD_HOME/logs/coordinator.log` |
| Host CLI unexpected-error log | `DOCKINGBIRD_HOME/logs/dockingbird.log` | `DOCKINGBIRD_HOME/logs/dockingbird.log` |

```bash
dockingbird status claude-1
dockingbird --json status claude-1
docker logs "$(dockingbird --json status claude-1 | python3 -c 'import json,sys; [print(d["fields"]["container"]) for line in sys.stdin for d in [json.loads(line)] if d.get("fields", {}).get("container")]' | head -n 1)"
```

## Diagnosing "failed, no error text from its tool" and rate limits

`dockingbird status` can report a turn as `failed, no error text from its tool.` even when the container did not crash. Two causes account for most occurrences:

1. **Provider rate or usage limit (`Usage limit reached`, HTTP 429, or expired OAuth sign-in).** Some CLI tools hit an account or 5-hour/weekly quota limit without writing a separate stderr line that the supervisor can surface.
2. **Transient turn hand-off fault (`NOT_TAKEN`).** On a screen agent, the harness may still be advancing its context window even though the paste check timed out.

Check which one happened before stopping the agent:

1. Run `dockingbird status NAME` and `dockingbird --json status NAME`. If `[fallback]` is configured, `rule_retry` shows the retry count and next retry time. Also check whether `context_used` is still advancing.
2. Inspect the container's recent output and harness transcript for `"Usage limit reached"`, `429`, or sign-in errors:

   ```bash
   docker logs --tail 80 <container>
   ```

3. Recover based on what you find:
   - **Expired sign-in:** refresh credentials on the host with `dockingbird login claude --here` (or `codex`, `agy`), then send a follow-up message or pick up the agent.
   - **Account usage limit hit:** configure `[fallback]` in your config to retry or fail over to another tool ([your own commands](your-own-commands.md#a-fallback-tool)), wait for the quota window to reset, or migrate the agent's work to another Dockingbird home or host signed in to an account with headroom ([hosts](hosts.md#move-or-migrate-an-agent-between-homes-or-hosts)).
   - **Transient `NOT_TAKEN` while context is still healthy:** send a continuation prompt with `dockingbird send NAME "Continue."` or attach to the screen with `dockingbird fleet attach --container <id>`.

## Diagnosing STALLED screen turns and non-TTY drops

By default, `dockingbird start` launches bus agents with a PTY screen (`spec.screen == "tty"`) so you can attach to them in a terminal or the GUI.

- **Turn ended with fault `STALLED`:** When a screen agent's turn ends with fault `STALLED` — because Dockingbird pasted a prompt and the tool did not accept it within 10 seconds (`TUI_PROMPT_ACCEPT_MS`) — Dockingbird retries Enter, clears the box if no person typed in it, and reports `TURN_UNSIGNALLED` or `STALLED`. Common causes are an open modal dialog, a permission prompt in an untrusted repo, or a hung tool call. Attach with `dockingbird fleet attach --container <id>` (or open the tab in `dockingbird ui`) to inspect the screen, send a follow-up with `dockingbird send NAME TEXT`, or restart in headless mode with `--no-screen`. (On Claude Code 2.1.333+, Dockingbird unwraps `<pasted_content>` blocks before matching long or multi-line pastes so they no longer misfire as `NOT_TAKEN`.)
- **Claude safety refusals and no silent model switching:** Every Claude agent runs with `CLAUDE_CODE_NO_MODEL_FALLBACK=1` and `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` in managed settings, so a refusal retries once on the same model and ends the turn classed `refusal` (reading up to 8 MiB from the transcript tail) instead of silently answering on a different model or hanging on a "Session paused" choice. That triggers any `[fallback.on]` refusal rule configured on the agent, and pressing Esc or Ctrl-C while a failure awaits classification preserves `failed` rather than downgrading it to `interrupted`.
- **Agent unexpectedly ran without a screen (`START_STREAM_FORM`):** Passing `--no-screen`, starting in an untrusted checkout (`START_NO_SCREEN_TRUST`), or passing tool flags that force non-interactive stream output causes Dockingbird to run the agent without a TTY screen (`spec.screen != "tty"`). Check `DOCKINGBIRD_HOME/agents/NAME/spec.json` or `dockingbird inspect config --agent NAME` right after launch if your workflow expects an interactive screen.

### What `unknown of 400K` and `asked; not confirmed by its tool yet` mean in `dockingbird status`

```bash
dockingbird status claude-1
```

In `dockingbird status`, context reads `unknown of <N>K` before the agent's first completed turn reports token usage, and `dockingbird set` changes (`--model`, `--effort`, `--compact-at`, `--skills`) apply at the **next turn boundary**, never mid-turn. Until that turn completes and reports its actual model and effort, `dockingbird status` shows `(asked; not confirmed by its tool yet)`. To unstick a genuinely hung agent without losing its work, run `dockingbird set NAME --stop-after-turn --for-pickup` (graceful) or `dockingbird stop NAME --for-pickup` (immediate).

## Inspecting spec.json, config, and container files

Do not run `dockingbird inspect NAME` — `inspect` accepts `swarm` or `config`, not a bare agent name. Use these commands to verify what a running agent actually booted with:

```bash
dockingbird inspect config --agent claude-1
dockingbird status claude-1
cat ~/.local/share/dockingbird/agents/claude-1/spec.json
```

`DOCKINGBIRD_HOME/agents/NAME/spec.json` records the exact launch settings for that agent (`spec.screen`, command/role name, skills, limits, and harness). To inspect files inside the running container's workspace or verify mounted skills directly:

```bash
docker exec <container> ls -la /work
docker exec <container> ls -la /tmp/home/.claude/skills /tmp/home/.agents/skills
```

## Extracting uncommitted work before stopping or cleaning

`dockingbird sync` moves only **committed and shared** commits back to your host checkout. Uncommitted edits and untracked files inside a container stay inside that container's copy:

- `dockingbird stop NAME` stops the container while keeping its copy so `dockingbird claude --as NAME` (or `codex`, `agy`, or your config's command) can pick it up later. Add `--for-pickup` (`dockingbird stop NAME --for-pickup`) to also keep `/tmp` and `/var/tmp`.
- `dockingbird clean NAME` deletes the stopped agent's kept copy permanently (after asking if unshared commits or uncommitted files remain).

Before stopping a container that you plan to discard or migrate to a different home/host:

1. Check `dockingbird status NAME` for uncommitted files or unshared commits, and run `dockingbird sync` for any committed work already shared.
2. Ask the agent to commit its changes, or inspect and export uncommitted changes directly from the running container:

   ```bash
   docker exec <container> git -C /work/<repo-name> status --short
   docker exec <container> git -C /work/<repo-name> diff > /tmp/agent-uncommitted.patch
   ```

3. Copy out any untracked files with `docker cp <container>:/work/<repo-name>/<path> ./` and save bus attachments with `dockingbird results NAME --to <dir>` before calling `dockingbird stop NAME`.

## When the coordinator will not start

If commands fail with [`COORDINATOR_NOT_RUNNING`](../troubleshooting.md#coordinator_not_running), [`COORDINATOR_UNHEALTHY`](../troubleshooting.md#coordinator_unhealthy), or [`LOGS_NOT_VISIBLE`](../troubleshooting.md#logs_not_visible):

1. Verify Docker Desktop (or Docker Engine on Linux) answers: `docker version`.
2. Read the coordinator's own log: `tail -n 80 ~/.local/share/dockingbird/logs/coordinator.log` (or under `homes/NAME/logs/coordinator.log` for a named home) and `logs/dockingbird.log`.
3. If `LOGS_NOT_VISIBLE` appears after deleting and recreating `DOCKINGBIRD_HOME/logs/`, restart Docker Desktop so its shared-folder mount refreshes.
4. Check `env | grep DOCKINGBIRD_NO_START` — when `DOCKINGBIRD_NO_START=1` is set, read-only commands will not wake an idle coordinator. Run a normal command without `DOCKINGBIRD_NO_START` to start it again.
5. Check `docker ps -a --filter label=dockingbird.role=coordinator` to see whether a crashed coordinator container holds a conflict or OOM exit code (`137`).

## Common command-name lookups

If Dockingbird prints `'<word>' is not a command`, check this table for the real command:

| Guessed command | Real Dockingbird command |
|---|---|
| `dockingbird list`, `ps`, `ls`, `agents` | `dockingbird status` (this home) or `dockingbird fleet agents` (every home and host) |
| `dockingbird inspect AGENT` | `dockingbird status AGENT` or `dockingbird inspect config --agent AGENT` |
| `dockingbird logs AGENT` | `docker logs <container>` (while running) or `DOCKINGBIRD_HOME/logs/agents/AGENT-*.log` (after exit) |
| `dockingbird inbox --show ROW` | `dockingbird read ROW` |
| `dockingbird read AGENT` | `dockingbird inbox AGENT` (list messages) then `dockingbird read ROW` |
| `dockingbird home` | `dockingbird homes` (list homes) or `dockingbird --home NAME <command>` |
| `dockingbird connect --list`, `connection` | `dockingbird connections [NAME]` |
| `dockingbird link`, `grant` | `dockingbird connect NAME ...` |
| `dockingbird attach` | `dockingbird fleet attach --container ID` (or `dockingbird claude --as NAME` for terminal agents) |
| `dockingbird roles`, `skills` | `dockingbird start --use ROLE --bus` / `--skills PATHS` / `dockingbird config list` |
| `dockingbird repos` | `dockingbird repo release --repository UUID` / `dockingbird repo forget PATH` |
