---
title: Block agents from running clean --all
summary: Install a reference PreToolUse safety hook and deny rules globally for Claude Code, Codex and Antigravity so no agent can wipe a Dockingbird home.
audience: daily
commands:
  - clean
  - clean NAME
  - clean --all
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Block agents from running `clean --all`

`dockingbird clean --all` removes an **entire Dockingbird home** — every running and stopped agent, its kept copy, unsynced commits, configs, connections, volumes and images across every repository in that home — never just the current working directory ([Clean and uninstall](../../docs/guides/clean-and-uninstall.md)). Coding agents sometimes mistake `clean --all` for a per-checkout cleanup and pass `--yes`.

This folder provides a zero-dependency reference `PreToolUse` safety hook and installer for **Claude Code**, **Codex**, and **Antigravity (Gemini)**:

- [deny_dockingbird_clean_all.py](deny_dockingbird_clean_all.py): single Python 3 stdlib hook script that auto-detects Antigravity (`run_command`), Claude Code (`Bash`), and Codex (`Bash` string or argv list) payloads and hard-denies any `dockingbird ... clean ... --all` invocation (in any flag order or wrapper, including `--home`, `--yes`, `env`, `ssh`, and subshells) as well as direct `rm` deletion of `~/.local/share/dockingbird`.
- [deny-dockingbird-clean-all.rules](deny-dockingbird-clean-all.rules): Codex ExecPolicy Starlark rules (`decision="forbidden"`).
- [install.py](install.py): idempotent global installer that merges the hook and native deny rules into `~/.claude`, `~/.codex`, and `~/.gemini` without overwriting existing hooks or permissions.
- [test_hook.py](test_hook.py): offline unit test suite covering all three harnesses and idempotent installation.

Safe commands stay allowed: `dockingbird status`, `dockingbird stop`, `dockingbird clean <agent-name>`, `dockingbird clean --help`, and removing a temporary clone folder outside `~/.local/share/dockingbird`.

## 1. Preview what the installer will change

```bash
python3 examples/block-clean-all-hook/install.py --dry-run
```

Done when each target harness (`claude`, `codex`, `antigravity`) prints the files it will install or update.

## 2. Install globally for Claude Code, Codex and Antigravity

```bash
python3 examples/block-clean-all-hook/install.py
```

Pass `--claude`, `--codex`, or `--agy` to install for a subset of harnesses. The installer creates missing directories, copies the hook script executable (`0755`), merges the hook entry and deny rules into existing JSON/TOML configs atomically, and runs a post-install check. The step is done when this line prints:

```text
OK: Dockingbird clean --all safety hook verified for agy, claude, codex under /Users/<you>
```

Restart any running Antigravity CLI, Claude Code, or Codex session so the newly registered global hooks and deny rules load on startup.

## 3. Verify the installation and run the unit tests

```bash
python3 examples/block-clean-all-hook/install.py --check
python3 examples/block-clean-all-hook/test_hook.py
```

Done when `--check` prints `OK: ...` and every test in `test_hook.py` prints `ok`.

If you also want to verify Codex's native ExecPolicy rules directly:

```bash
codex execpolicy check --rules ~/.codex/rules/deny-dockingbird-clean-all.rules -- dockingbird clean --all
```

Done when the JSON output shows `"decision":"forbidden"`.

## What gets installed per harness

| Harness | Hook script | Config updated | Extra native guardrail |
|---|---|---|---|
| **Claude Code** | `~/.claude/hooks/deny-dockingbird-clean-all.py` | `~/.claude/settings.json` (`hooks.PreToolUse`, matcher `Bash`) | `permissions.deny` rules in `~/.claude/settings.json` |
| **Codex** | `~/.codex/hooks/deny-dockingbird-clean-all.py` | `~/.codex/hooks.json` (`hooks.PreToolUse`, matcher `Bash`) and `~/.codex/config.toml` (`[features] hooks = true`) | `~/.codex/rules/deny-dockingbird-clean-all.rules` (`decision="forbidden"`) |
| **Antigravity** | `~/.gemini/config/scripts/deny-dockingbird-clean-all.py` | `~/.gemini/config/hooks.json` (`PreToolUse`, matcher `run_command`) | `permissions.deny` rules in `~/.gemini/antigravity-cli/settings.json` |
