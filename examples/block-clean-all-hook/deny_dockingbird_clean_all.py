#!/usr/bin/env python3
"""Reference PreToolUse safety hook: hard-deny `dockingbird clean --all`.

Works with all three Dockingbird-supported coding-agent harnesses using the
Python standard library only (auto-detected from the stdin JSON payload):

- Antigravity (CLI / App / IDE):
    stdin:  {"toolCall": {"name": "run_command", "args": {"CommandLine": "..."}}}
    stdout: {"decision": "deny", "reason": "..."} or {"decision": "allow"}
- Claude Code and Codex:
    stdin:  {"tool_name": "Bash", "tool_input": {"command": "..." | ["bash", "-lc", "..."]}}
    stdout: {"hookSpecificOutput": {"hookEventName": "PreToolUse",
             "permissionDecision": "deny", "permissionDecisionReason": "..."}}
            (empty stdout with exit code 0 when allowed)

Why this hook exists:
`dockingbird clean --all` wipes an ENTIRE Dockingbird home (every running and
stopped agent, its kept copy, configs, connections, volumes, images, and
unsynced agent commits across every repository in that home) — NOT just the
current working directory. This hook permanently blocks `dockingbird clean --all`
(in any flag order or shell wrapper) and direct `rm` deletion of a Dockingbird
home under `~/.local/share/dockingbird`.
"""

from __future__ import annotations

import json
import re
import shlex
import sys

# Matches any shell command invoking `dockingbird` with `clean` and `--all`
# in any flag order or wrapper (`--home <name>`, `--yes`, `env`, `ssh`, subshells, etc.).
DOCKINGBIRD_CLEAN_ALL_PATTERNS = (
    re.compile(r"\bdockingbird\b[^\n]*\bclean\b[^\n]*--all(?:\b|=)", re.IGNORECASE),
    re.compile(r"\bdockingbird\b[^\n]*--all(?:\b|=)[^\n]*\bclean\b", re.IGNORECASE),
)

# Blocks direct `rm` deletion of the Dockingbird home root or any named home.
RM_DOCKINGBIRD_HOME_PATTERN = re.compile(
    r"\brm\b[^\n]*\.local/share/dockingbird(?:/homes(?:/[^\s;&|\"']+)?)?(?:\s|/|$|[\"';&|])",
    re.IGNORECASE,
)

DENY_REASON_CLEAN_ALL = (
    "BLOCKED by Dockingbird safety hook: `dockingbird clean --all` wipes an ENTIRE "
    "Dockingbird home (all running and stopped agents, configs, connections, volumes, "
    "and unsynced work across every repo in that home), not just one checkout. "
    "To remove a temporary clone, delete the clone directory only; to remove one "
    "stopped agent, use `dockingbird clean <agent-name>`."
)

DENY_REASON_RM_HOME = (
    "BLOCKED by Dockingbird safety hook: deleting `~/.local/share/dockingbird` or a "
    "named Dockingbird home directory via `rm` is forbidden."
)


def check_command(command: str) -> tuple[bool, str]:
    """Return `(blocked, reason)` for a shell command string."""
    if not command:
        return False, ""
    for pattern in DOCKINGBIRD_CLEAN_ALL_PATTERNS:
        if pattern.search(command):
            return True, DENY_REASON_CLEAN_ALL
    if RM_DOCKINGBIRD_HOME_PATTERN.search(command):
        return True, DENY_REASON_RM_HOME
    return False, ""


def _extract_claude_or_codex_command(payload: dict) -> str | None:
    tool_name = payload.get("tool_name")
    if tool_name not in ("Bash", "bash", "shell", "local_shell"):
        return None
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return None
    cmd = tool_input.get("command")
    if isinstance(cmd, list) and all(isinstance(w, str) for w in cmd):
        if len(cmd) >= 3 and cmd[-2] in ("-c", "-lc"):
            return cmd[-1]
        return shlex.join(cmd)
    if isinstance(cmd, str):
        return cmd
    return None


def evaluate_payload(payload: dict) -> tuple[str, dict | None]:
    """Evaluate a PreToolUse JSON payload and return `(harness, response_dict_or_none)`."""
    if "toolCall" in payload:
        tool_call = payload.get("toolCall") or {}
        if tool_call.get("name") != "run_command":
            return "antigravity", {"decision": "allow"}
        args = tool_call.get("args") or {}
        cmd = str(args.get("CommandLine") or "")
        blocked, reason = check_command(cmd)
        if blocked:
            return "antigravity", {"decision": "deny", "reason": reason}
        return "antigravity", {"decision": "allow"}

    cmd = _extract_claude_or_codex_command(payload)
    if cmd is not None:
        blocked, reason = check_command(cmd)
        if blocked:
            return "claude_codex", {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
    return "claude_codex", None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception as exc:
        # Fail closed on unreadable hook payloads.
        reason = f"Dockingbird safety hook failed to parse stdin JSON: {exc}"
        print(
            json.dumps(
                {
                    "decision": "deny",
                    "reason": reason,
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason,
                    },
                }
            )
        )
        return 0

    if not isinstance(payload, dict):
        return 0

    _harness, response = evaluate_payload(payload)
    if response is not None:
        print(json.dumps(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
