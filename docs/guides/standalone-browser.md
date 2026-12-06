---
title: Use the containerized browser from an external host agent
summary: Run Dockingbird's hardened headed Chrome sidecar directly from Claude Code, Codex, Antigravity, OpenCode, or any external host agent on macOS or Linux via dockingbird browser mcp, with zero agent container, real X11 human-like input, egress isolation, and live VNC takeover.
audience: daily
commands:
  - browser start
  - browser stop
  - browser list
  - browser watch
  - browser mcp
  - watch
---

# Use the containerized browser from an external host agent

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

If you launch an agent directly on your Mac or Linux host outside Dockingbird—such as Claude Code, Codex, Antigravity (`agy`), OpenCode, or a local script—you can give it Dockingbird's hardened, headed Google Chrome browser container **without running a Dockingbird agent container** to proxy tool calls.

`dockingbird browser` runs the same containerized headed Chrome sidecar (`Xvfb`, `fluxbox`, Chrome, real X11 XTEST human-like mouse and keyboard input, optional Smokescreen egress isolation, zero published host ports, and live VNC takeover) and exposes all 11 Chrome `browser_*` tools directly to any external host agent over stdio MCP via `dockingbird browser mcp`.

- Looking to give an agent **inside** a Dockingbird container its own browser? See [An agent's own browser](agent-browser.md).
- Looking to delegate tasks from your host harness to containerized Dockingbird agents? See [Start agents from your own Claude Code, Codex or Antigravity](mcp-server.md).

## Before you start

- Docker is running and Dockingbird is set up (`dockingbird status` must not say Dockingbird isn't set up yet).
- The first standalone browser start on a new Dockingbird version builds the browser stage of Dockingbird's image once (reusing the same browser image as container agents).

## Connect an external host agent via `dockingbird browser mcp`

Configure your host agent's MCP client to launch `dockingbird browser mcp` over stdio. Your host agent starts and stops the MCP server automatically—you do not need to run an agent container inside Dockingbird.

### Standard MCP JSON definition (Antigravity `mcp_config.json`, Claude Desktop, OpenCode, or any MCP client)

Ephemeral browser (lazy-starts Chrome on the first `browser_open` and tears the container down automatically when the MCP session exits or `browser_release` is called):

```json
{
  "mcpServers": {
    "dockingbird-browser": {
      "command": "dockingbird",
      "args": ["browser", "mcp"]
    }
  }
}
```

Restrict the browser's network to an explicit allowlist:

```json
{
  "mcpServers": {
    "dockingbird-browser": {
      "command": "dockingbird",
      "args": ["browser", "mcp", "--egress", "allowlist", "--allow", "example.com", "--allow", "github"]
    }
  }
}
```

Attach to a named persistent browser you started earlier (tabs and session state stay alive across host agent sessions):

```json
{
  "mcpServers": {
    "dockingbird-browser": {
      "command": "dockingbird",
      "args": ["browser", "mcp", "--as", "research"]
    }
  }
}
```

If you use a non-default Dockingbird home, pass `"env": {"DOCKINGBIRD_HOME": "/path/to/home"}` (or pass `--home NAME` before `browser` in `args`).

### Claude Code and Codex CLI

Add the standalone browser MCP server to Claude Code or Codex on your host:

```bash
claude mcp add --scope user dockingbird-browser -- dockingbird browser mcp
codex mcp add dockingbird-browser -- dockingbird browser mcp
```

Your host MCP client invokes one of these stdio server forms:

```bash
dockingbird browser mcp
dockingbird browser mcp --as research
dockingbird browser mcp --egress allowlist --allow example.com
```

## Choose a lifecycle: ephemeral vs persistent

`dockingbird browser mcp` supports a hybrid lifecycle so you can choose between automatic zero-cleanup sessions and long-lived browsers you watch or share across turns.

### Ephemeral mode (default)

When `dockingbird browser mcp` is launched without `--as NAME` (or with `--as NAME` when no persistent browser of that name is currently running):

1. `initialize` and `tools/list` touch nothing in Docker—no container starts until the agent calls `browser_open`.
2. On the first `browser_open`, Dockingbird starts a standalone Chrome sidecar (`persistent: false`, bound to the MCP process PID) and navigates to the URL.
3. Calling `browser_release` disconnects and tears down the browser container, socket volume, egress proxy/network, screenshot folder, and record (`{"released": true, "stopped": true}`).
4. Closing MCP stdio (EOF, `SIGINT`, or `SIGTERM`) also tears down the ephemeral browser automatically—even if the agent never called `browser_release`. If the host process is killed with `SIGKILL`, Dockingbird's sweep detects the dead PID and cleans up the orphaned sidecar automatically.

### Persistent mode (`dockingbird browser start`)

Start a long-lived standalone browser when you want tabs, logins, or a VNC window to survive across multiple host agent runs:

```bash
dockingbird browser start --as research --egress full
```

The step is done when Dockingbird prints:

```text
Browser research is running (egress: full).
Watch live: dockingbird browser watch research
```

- Pass `--as NAME` to pick a slug, or omit `--as` to allocate `browser-1`, `browser-2`, and so on.
- Pass `--json` before `browser` (`dockingbird --json browser start --as research`) for machine-readable output (`name`, `egress`, `lifecycle`, `container`, `created_at`).
- When an external host agent runs `dockingbird browser mcp --as research`, it attaches to that running container. Calling `browser_release` or exiting MCP stdio disconnects cleanly while leaving the container running (`{"released": true, "stopped": false}`).
- Do not pass `--egress` or `--allow` to `dockingbird browser mcp --as research` while `research` is already running—Dockingbird refuses with [`BROWSER_ATTACH_OPTIONS`](../troubleshooting.md#browser_attach_options) instead of silently ignoring your flags.

## Manage standalone browsers from the CLI

| Command | What it does |
|---|---|
| `dockingbird browser start [--as NAME] [--egress MODE] [--allow ENTRY]...` | Starts a persistent standalone browser container (`dockingbird-browser-NAME`). |
| `dockingbird browser list [--json]` | Lists all standalone browsers with name, running state, lifecycle (`persistent` or `ephemeral`), egress mode, and start time. |
| `dockingbird browser watch NAME [--no-open]` | Opens the live VNC viewer to observe or take over a standalone browser's screen. `dockingbird watch NAME` works too. |
| `dockingbird browser stop NAME [NAME ...]` | Stops and removes one or more standalone browsers along with their socket volumes, egress proxies/networks, screenshot folders, and records. |
| `dockingbird browser stop --all` | Stops and removes every standalone browser in this Dockingbird home. |
| `dockingbird browser mcp [--as NAME] [--egress MODE] [--allow ENTRY]...` | Runs the stdio MCP server exposing the 11 `browser_*` tools directly to an external host client. |

Example workflow:

```bash
dockingbird browser start --as research --egress allowlist --allow example.com
dockingbird browser list
dockingbird browser watch research
dockingbird browser stop research
```

Done lines:

```text
Browser research is running (egress: allowlist).
Watch live: dockingbird browser watch research
Stopped browser research.
```

## Egress isolation

Standalone browsers support three egress modes:

- `full` (default when your home's default egress is not `models`): direct outbound network access with no proxy.
- `allowlist` with one or more `--allow ENTRY` hostnames or presets (for example `--egress allowlist --allow example.com --allow github`, or `--allow example.com` alone which implies `allowlist`): traffic passes through a dedicated Smokescreen proxy allowing **only** the entries you listed (no model-provider API hosts are added automatically).
- `none`: no network interface inside the browser container.

`--egress models` is refused with [`BROWSER_EGRESS_INVALID`](../troubleshooting.md#browser_egress_invalid) because standalone browsers have no agent harness.

## The 11 `browser_*` MCP tools

`dockingbird browser mcp` serves closed schemas (`additionalProperties: false`) for the 11 Chrome tools over stdio JSON-RPC, driving Chrome through real X11 XTEST mouse and keyboard input (`input: "system"`, `isTrusted: true`, `navigator.webdriver: false`) with zero published host ports:

| Tool | Required | Optional | What it does |
|---|---|---|---|
| `browser_open` | `url` | `tab` | Opens or navigates a tab (lazily starts an ephemeral sidecar if needed) and returns `browser`, `input`, `tab`, `url`, `title`, visible `text`, and visible form `fields`. |
| `browser_read` | none | `tab`, `max_chars` | Reads the active tab's URL, title, visible text, and visible form fields without field values. |
| `browser_click` | `selector` or (`x`, `y`) | `tab` | Moves along a human-like path and clicks an element or viewport coordinate via X11 XTEST. |
| `browser_type` | `selector`, `value` | `tab`, `submit` | Focuses `selector` and types text at human pacing, optionally submitting with Enter. |
| `browser_press` | `key` | `tab` | Sends a single key press (for example `Enter`, `Tab`, `Escape`). |
| `browser_hover` | `selector` or (`x`, `y`) | `tab` | Moves the pointer along a human-like path to hover over an element or coordinate. |
| `browser_scroll` | `dx` and/or `dy` | `tab`, `selector`, `x`, `y` | Scrolls horizontally or vertically at the target or viewport center. |
| `browser_drag` | (`selector` or (`x`, `y`)), `to_x`, `to_y` | `tab` | Drags from a start element or coordinate to `(to_x, to_y)`. |
| `browser_screenshot` | none | `tab` | Captures a PNG screenshot directly to `DOCKINGBIRD_HOME/browsers/<name>-screenshots/` (mode `0700` folder, `0600` files) and returns the host file path so your external host agent can inspect the image directly. |
| `browser_cdp` | `method` | `tab`, `params` | Sends any Chrome DevTools Protocol command to the tab. |
| `browser_release` | none | none | Releases the browser session. Leaves a persistent browser running (`stopped: false`), or tears down an ephemeral browser (`stopped: true`). Calling non-open tools afterwards returns `no-session` until `browser_open` is called again. |

## Security and isolation

- **Zero published ports:** `dockingbird browser mcp` bridges the sidecar's Unix socket (`/dockingbird/browser/browser.sock`) over `docker exec --interactive`. No container port is published on your host.
- **No host profile exposure:** The browser runs inside the Linux container under Dockingbird's browser seccomp profile, completely isolated from your host browser cookies, profiles, and filesystem.
- **Name collision protection:** Standalone browser names share the slug namespace with agents and agent browsers, so starting an agent with an in-use standalone browser name fails with [`BROWSER_AGENT_NAME_CONFLICT`](../troubleshooting.md#browser_agent_name_conflict) and vice versa ([`BROWSER_NAME_IN_USE`](../troubleshooting.md#browser_name_in_use)).
- **Screenshots and records:** Metadata lives in `DOCKINGBIRD_HOME/browsers/<name>.json` (`0600` inside a `0700` folder) and screenshots live in `DOCKINGBIRD_HOME/browsers/<name>-screenshots/`. Both are removed by `dockingbird browser stop` (or automatically on ephemeral exit / `dockingbird clean --all`).

## When it fails

| Message | What happened | What to do |
|---|---|---|
| [`BROWSER_NAME_IN_USE`](../troubleshooting.md#browser_name_in_use) | `--as NAME` is already held by an agent, an agent's browser, or a running standalone browser | Pick another `--as NAME` or run `dockingbird browser list` |
| [`BROWSER_NAME_INVALID`](../troubleshooting.md#browser_name_invalid) | The browser name is not a valid lowercase slug | Use lowercase letters, digits, and hyphens starting with a letter or digit |
| [`BROWSER_EGRESS_INVALID`](../troubleshooting.md#browser_egress_invalid) | Invalid `--egress`/`--allow` combination (for example `--egress models` or `--egress allowlist` without `--allow`) | Pass `--egress full`, `--egress allowlist --allow HOST`, or `--egress none` |
| [`BROWSER_ATTACH_OPTIONS`](../troubleshooting.md#browser_attach_options) | Passed `--egress` or `--allow` to `browser mcp --as NAME` while `NAME` is already running | Omit `--egress` and `--allow` to attach, or stop and restart `NAME` with the new egress settings |
| [`BROWSER_NOT_FOUND`](../troubleshooting.md#browser_not_found) | `dockingbird browser stop NAME` named no recorded standalone browser | Run `dockingbird browser list` to see active standalone browsers |
| [`BROWSER_STOP_TARGET_REQUIRED`](../troubleshooting.md#browser_stop_target_required) | `dockingbird browser stop` was run with neither names nor `--all` | Pass one or more browser names or `--all` |
| [`BROWSER_STOP_NAMES_WITH_ALL`](../troubleshooting.md#browser_stop_names_with_all) | `dockingbird browser stop` received both browser names and `--all` | Pass either browser names or `--all`, not both |
| [`BROWSER_AGENT_NAME_CONFLICT`](../troubleshooting.md#browser_agent_name_conflict) | Tried to start a Dockingbird agent using a name already held by a standalone browser | Stop the standalone browser with `dockingbird browser stop NAME` or pick another agent name |
| [`BROWSER_SIDECAR_FAILED`](../troubleshooting.md#browser_sidecar_failed) | The sidecar container failed to start or did not report ready in time | Inspect the quoted log lines and run the command again |
| [`BROWSER_VNC_UNAVAILABLE`](../troubleshooting.md#browser_vnc_unavailable) | `browser watch` could not connect to the sidecar's VNC server | Check `dockingbird browser list` and restart the browser if it exited |
