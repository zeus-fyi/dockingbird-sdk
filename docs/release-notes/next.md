---
title: Next release, draft
summary: The draft notes of the next Dockingbird release, written as its changes land.
audience: daily
commands:
  - dockingbird status
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Next release, draft

| | |
|---|---|
| Entries | v0.15.76 (standalone `dockingbird browser` sidecar, `dockingbird-gui 0.1.28`, `attach_argv` long-slug fix) |
| Released versions | [v0.15.72 to v0.15.75](changes-v0.15.72-to-v0.15.75.md), [v0.15.65 to v0.15.71](changes-v0.15.65-to-v0.15.71.md), [v0.15.29 to v0.15.64](changes-v0.15.29-to-v0.15.64.md), [v0.7.0 to v0.15.28](changes-v0.7.0-to-v0.15.28.md) and [v0.6.5](v0.6.5.md) |
| Stable releases | [Stable releases](../stable-notes/README.md) |
| Changelog | [CHANGELOG.md](../../CHANGELOG.md) |

## v0.15.76

- **Standalone host browser sidecar (`dockingbird browser`):** run Dockingbird's hardened Chromium/X11 browser sidecar directly for external host agents (Claude Code, Codex, Antigravity, OpenCode, or scripts) over stdio MCP without starting an agent container (`dockingbird browser start|stop|list|watch|mcp`). See [standalone host browser](../guides/standalone-browser.md).
- **`dockingbird-gui` `0.1.28`:** clicking a sidebar agent whose TTY `attach_argv` is absent (for example a remote agent on another host or a row with omitted `attach_argv`) now falls back to `open_argv`, opening the agent's harness view instead of doing nothing. See [the GUI](../guides/gui.md).
- **Preserve long agent names in `status --json` `attach_argv`:** valid 57–63 character agent slugs in `attach_argv` are no longer truncated at 56 characters with `...`.
