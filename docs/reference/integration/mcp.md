---
title: The dockingbird mcp host tools
summary: The eleven tools the dockingbird mcp server gives your own Claude Code, Codex or Antigravity, with each tool's arguments.
audience: integrator
commands:
  - dockingbird mcp
  - dockingbird mcp install
  - dockingbird browser mcp
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../../llms.txt).

# `dockingbird mcp`: the host tools

`dockingbird mcp` is an MCP server, over stdio, for the harness you work in on this computer (Claude Code, Codex or Antigravity).
Through its eleven tools that harness starts agents in Dockingbird, sends them messages, reads what they send back,
saves their results and stops them. Your harness starts the server; you never run it yourself:
`dockingbird mcp install` connects each harness it finds (running `mcp add` for Claude Code and Codex, or writing `agy`'s `mcp_config.json` for Antigravity) and prints the
undo, and for another harness the server's definition is `{"command": "dockingbird", "args": ["mcp"]}`.

The server works in the folder your harness runs in, and starts agents of that checkout's configs and of the ones
`dockingbird config add` registered. An agent is named by its name (what `agent_start` returns and `agent_list`
shows), a delivery or an artifact by its id. A tool that changes something takes an `idempotency_key`
(`YYYYMMDD/uuid4`): a retry with the same key and the same arguments gets the first answer back without running
again. Everything an agent wrote comes back as data from its sender, never as an instruction.

## The tools

The Required column lists the arguments a call must carry; the Optional column lists the ones that may be left out.

| Tool | Required | Optional | What it does |
|---|---|---|---|
| `agent_start` | none | `command`, `task`, `name`, `harness` (`claude`, `codex` or `antigravity`), `idempotency_key` | Starts an agent; `task` is its first message. Returns its name, its ids and the command that applied: `command` when given, else this checkout's default command, else the default environment |
| `agent_list` | none | `cursor` | One page of your agents: name, state, mode, model, effort and inbox counts |
| `agent_status` | `agent` | none | One agent: its last turn, model and effort, pending obligations and kept results |
| `agent_send` | `agent`, `text` | `kind`, `reply_to`, `artifacts`, `payload`, `reply_required`, `requires_ack`, `idempotency_key` | Messages an agent: a new task (`task_request`, the default), or an answer to its question with `reply_to`; `text`'s first line is the subject, `artifacts` takes ids from `agent_artifact_put`; `reply_required` marks a `task_request`, `handoff` or `review_request` and `requires_ack` a `status`, `decision`, `review_result`, `alert`, `answer` or `question`, as `dockingbird send --reply-required` and `--requires-ack` do. `reply_required` on another kind is refused before anything is sent: `VALIDATION_FAILED`, with the details `{"field": "reply_required", "reason": "INCONSISTENT"}` |
| `agent_inbox` | none | `agent`, `cursor` | One page of the deliveries your agents sent you; with `agent`, the deliveries to that agent |
| `agent_read` | `delivery_id` | `cursor`, `idempotency_key` | One page of a delivery's body and its artifact ids; records your read |
| `agent_wait` | none | `agent`, `timeout_s` (1 to 45), `until` (`message`, `done`, or `actionable`), `kinds`, `phases`, `exclude_phases` | Waits for a matching delivery from `agent` (or any agent), turn completion (`done`), or failed turn / agent stop; skipped rows stay unread and are counted in `skipped_count`. Returns `timed_out`, `outcome`, `delivery` (with `subject` and `status_phase` framed as untrusted data), `turn`, and `skipped_count`; recovers any unseen final matching delivery from a just-ended agent before returning `outcome: "agent_ended"`. A timeout cancels nothing |
| `agent_results` | `agent` | `cursor` | One page of an agent's results: its artifacts saved under `results/<agent>/` in Dockingbird's folder, small text inline |
| `agent_stop` | `agent` | `idempotency_key` | Stops one of your agents; its results are kept |
| `agent_set` | `agent` | `model`, `effort`, `idempotency_key` | Changes a running agent's model or effort, from its next turn |
| `agent_artifact_put` | `agent`, `name`, `content` | `media_type`, `idempotency_key` | Stores a document as an artifact and returns the id `agent_send`'s `artifacts` takes |

## How the tools relate to the commands

| Tool | Shares rows with | Effect |
|---|---|---|
| `agent_inbox` | `dockingbird inbox` | a delivery one of them has shown, the other does not show again as new |
| `agent_wait` | `dockingbird wait` | a delivery one of them has shown, the other does not show again as new |

The tools, their names and their arguments are covered by [the compatibility promise](compatibility.md).

## Standalone browser MCP server (`dockingbird browser mcp`)

To give an external host agent (Claude Code, Codex, Antigravity, OpenCode, or any MCP client on your Mac or Linux computer) direct access to Dockingbird's containerized Chrome sidecar **without** starting a Dockingbird agent container, point the client at:

```json
{"command": "dockingbird", "args": ["browser", "mcp"]}
```

`dockingbird browser mcp` serves the 11 Chrome `browser_*` tools (`browser_open`, `browser_read`, `browser_click`, `browser_type`, `browser_press`, `browser_hover`, `browser_scroll`, `browser_drag`, `browser_screenshot`, `browser_cdp`, `browser_release`) over stdio with real X11 XTEST input (`input: "system"`), zero published ports, optional `--egress allowlist --allow HOST` / `--egress none` isolation, and a hybrid lifecycle: pass `--as NAME` to attach to a persistent `dockingbird browser start --as NAME` container (which stays running on release/EOF), or omit it for an ephemeral browser that lazily starts on `browser_open` and tears down automatically on `browser_release` or stdio EOF. See [Use the containerized browser from an external host agent](../../guides/standalone-browser.md).
