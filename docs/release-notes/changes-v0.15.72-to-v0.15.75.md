---
title: Dockingbird changes from v0.15.72 to v0.15.75
summary: One page of the customer-facing changes in each release from v0.15.72 to v0.15.75, newest first, covering OpenCode GA as the fourth harness, dockingbird-gui 0.1.27, connect --identifier-first for username-first logins, the Claude screen-mode retry fix, AGENT_FEEDER_FAILED log traceback frames, and the refreshed offline docs index.
audience: daily
commands:
  - dockingbird opencode
  - dockingbird login opencode
  - dockingbird logout opencode
  - dockingbird connect
  - dockingbird docs
  - dockingbird ask
  - dockingbird ui --install
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Dockingbird changes from v0.15.72 to v0.15.75

This page lists the customer-facing changes across releases v0.15.72 through v0.15.75, newest first. Earlier releases are on [v0.15.65 to v0.15.71](changes-v0.15.65-to-v0.15.71.md), [v0.15.29 to v0.15.64](changes-v0.15.29-to-v0.15.64.md), [v0.7.0 to v0.15.28](changes-v0.7.0-to-v0.15.28.md) and [v0.6.5](v0.6.5.md); [the next release's draft](next.md) holds unreleased changes. [Updates](../guides/updates.md) explains `dockingbird update`, and [Commands](../reference/commands.md) lists every argument.

## v0.15.75

- **OpenCode GA, the fourth harness:** `dockingbird start --bus --harness opencode -- --model PROVIDER/MODEL` starts OpenCode bus agents, and `dockingbird opencode -- --model PROVIDER/MODEL` starts, picks up or reconnects one at your terminal in its own container. Seven hosted providers are supported (`zai`, `zai-coding-plan`, `zhipuai`, `zhipuai-coding-plan`, `alibaba`, `alibaba-cn` and `openrouter`), each with its own key from `dockingbird login opencode --provider <id> --api-key` (removed by `dockingbird logout opencode [--provider <id>]`), and an agent receives only its model's provider key. A `local_model` on Docker Model Runner vLLM (`dockingbird-local/<tag>`, with a context of at least 49152 tokens) needs no key. Effort is `low`, `medium` or `high`. OpenCode takes no `--compact-at`, and refuses `--harness-config` and fallback to or from it (`OPENCODE_LATER`). Fleet and swarm placement requires `opencode/<provider id>` on the target home, and OpenCode release archives are verified by SHA-256 and GitHub Sigstore artifact attestation, offline, before extraction. See [Claude Code, Codex, Antigravity and OpenCode](../concepts/claude-code-and-codex.md) and [Sign-in and API keys](../guides/sign-in-and-api-keys.md).
- **`dockingbird-gui` `0.1.27`:** the pinned GUI gains OpenCode parity (an emerald tile, a `◉` badge, and `OpenCode` start, reattach and panes), runs the canonical `agy` command in its forms for Antigravity, and keeps the tab of a running container whose agent failed (`STATUS_FAILED`) open, with the container lifecycle hardened. See [the GUI](../guides/gui.md).
- **Refreshed bundled offline docs index:** `dockingbird docs`, `dockingbird ask` and the `bus_docs` tool search the updated pages and catalogue, including the OpenCode messages. See [Search the docs](../search.md).

## v0.15.74

- **`dockingbird connect NAME --vault gopass --identifier-first ALIAS`:** marks a vault login whose page asks for the username first and the password on a second step, so the agent can sign in to username-first pages. See [Connections](../guides/connections.md).

## v0.15.73

- **Claude screen-mode retry keeps the agent:** a retry after a failed turn on a screen-mode Claude agent no longer stops the agent.
- **Feeder failure diagnostics (`AGENT_FEEDER_FAILED`):** the agent's `FEEDER_FAILED` log entry (surfaced to operators as `AGENT_FEEDER_FAILED`) now records the innermost traceback frame as `module.function:line`, while keeping exception text out of logs.

## v0.15.72

- **Synced bundled docs index:** aligns the bundled docs with personal non-commercial signup and the one-step `sh` installer, and with `dockingbird docs`, `dockingbird ask` and `bus_docs`. See [stable notes for v0.15.72](../stable-notes/v0.15.72.md).
