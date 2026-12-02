#!/usr/bin/env python3
"""Unit tests for deny_dockingbird_clean_all.py and install.py (stdlib only)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOOK_PATH = HERE / "deny_dockingbird_clean_all.py"
INSTALL_PATH = HERE / "install.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook_mod = _load_module("deny_dockingbird_clean_all", HOOK_PATH)
install_mod = _load_module("install", INSTALL_PATH)


def _run_hook(payload_text: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(HOOK_PATH)],
        input=payload_text,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


class TestDenyHook(unittest.TestCase):
    BLOCKED = [
        "dockingbird clean --all",
        "dockingbird --home zeusfyi clean --all --yes",
        "(cd /tmp/x && env -u DOCKINGBIRD_HOME dockingbird --home alethia clean --all --yes)",
        "ssh studio1 'dockingbird clean --all'",
        "dockingbird --all clean",
        "dockingbird clean --yes --all",
        "/usr/local/bin/dockingbird clean --all",
        "rm -rf ~/.local/share/dockingbird/homes/zeusfyi",
        "rm -rf /Users/alice/.local/share/dockingbird",
    ]

    ALLOWED = [
        "dockingbird status",
        "dockingbird --home zeusfyi stop my-agent --yes",
        "dockingbird clean my-stopped-agent",
        "dockingbird clean --help",
        "rm -rf /tmp/dr-temp-clone",
        "git status",
    ]

    def test_antigravity_blocked_and_allowed(self) -> None:
        for cmd in self.BLOCKED:
            out = json.loads(
                _run_hook(
                    json.dumps(
                        {
                            "hookEventName": "PreToolUse",
                            "toolCall": {"id": "1", "name": "run_command", "args": {"CommandLine": cmd}},
                        }
                    )
                )
            )
            self.assertEqual(out["decision"], "deny", f"Expected deny for: {cmd}")
            self.assertIn("BLOCKED", out["reason"])

        for cmd in self.ALLOWED:
            out = json.loads(
                _run_hook(
                    json.dumps(
                        {
                            "hookEventName": "PreToolUse",
                            "toolCall": {"id": "1", "name": "run_command", "args": {"CommandLine": cmd}},
                        }
                    )
                )
            )
            self.assertEqual(out["decision"], "allow", f"Expected allow for: {cmd}")

    def test_claude_and_codex_blocked_and_allowed(self) -> None:
        for cmd in self.BLOCKED:
            out = json.loads(
                _run_hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}}))
            )
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", cmd)

            # Codex argv list form: ["bash", "-lc", cmd]
            out_argv = json.loads(
                _run_hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": ["bash", "-lc", cmd]}}))
            )
            self.assertEqual(out_argv["hookSpecificOutput"]["permissionDecision"], "deny", cmd)

        for cmd in self.ALLOWED:
            raw = _run_hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}}))
            self.assertEqual(raw, "", f"Expected empty allow stdout for: {cmd}")

    def test_non_shell_tools_allowed(self) -> None:
        out_agy = json.loads(
            _run_hook(
                json.dumps(
                    {
                        "hookEventName": "PreToolUse",
                        "toolCall": {"id": "1", "name": "read_file", "args": {"Path": "/tmp/foo"}},
                    }
                )
            )
        )
        self.assertEqual(out_agy["decision"], "allow")

        raw_cc = _run_hook(json.dumps({"tool_name": "Read", "tool_input": {"file_path": "/tmp/foo"}}))
        self.assertEqual(raw_cc, "")

    def test_bad_json_fails_closed(self) -> None:
        out = json.loads(_run_hook("{not-json"))
        self.assertEqual(out["decision"], "deny")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")


class TestInstaller(unittest.TestCase):
    def test_install_preserves_existing_configs_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            # Pre-populate existing configs across all 3 harnesses.
            (home / ".claude").mkdir(parents=True)
            (home / ".claude" / "settings.json").write_text(
                json.dumps(
                    {
                        "hooks": {
                            "PreToolUse": [
                                {"matcher": "Bash|Read", "hooks": [{"type": "command", "command": "/tmp/other.py"}]}
                            ]
                        },
                        "permissions": {"allow": ["Bash(git status)"], "deny": ["Bash(sudo *)"]},
                    }
                ),
                encoding="utf-8",
            )
            (home / ".codex").mkdir(parents=True)
            (home / ".codex" / "hooks.json").write_text(
                json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "true"}]}]}}),
                encoding="utf-8",
            )
            (home / ".codex" / "config.toml").write_text('model = "gpt-6.2-sol"\n', encoding="utf-8")
            (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
            (home / ".gemini" / "antigravity-cli" / "settings.json").write_text(
                json.dumps({"permissions": {"allow": ["command(claude)"]}}),
                encoding="utf-8",
            )

            # First install
            self.assertEqual(install_mod.main(["--home-dir", str(home)]), 0)
            # Second install (idempotent)
            self.assertEqual(install_mod.main(["--home-dir", str(home)]), 0)
            # Verification check
            self.assertEqual(install_mod.main(["--home-dir", str(home), "--check"]), 0)

            # Existing Claude hook and allow/deny rules preserved without duplicating our hook.
            cc = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cc["hooks"]["PreToolUse"]), 2)
            self.assertIn("Bash(git status)", cc["permissions"]["allow"])
            self.assertIn("Bash(sudo *)", cc["permissions"]["deny"])

            # Existing Codex SessionStart hook preserved, PreToolUse added once, [features] hooks = true added.
            cx = json.loads((home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cx["hooks"]["SessionStart"]), 1)
            self.assertEqual(len(cx["hooks"]["PreToolUse"]), 1)
            self.assertTrue((home / ".codex" / "rules" / "deny-dockingbird-clean-all.rules").exists())
            toml_text = (home / ".codex" / "config.toml").read_text(encoding="utf-8")
            self.assertIn("[features]", toml_text)
            self.assertIn("hooks = true", toml_text)

            # Antigravity hooks.json and permissions.deny present alongside existing allow rule.
            agy_hooks = json.loads((home / ".gemini" / "config" / "hooks.json").read_text(encoding="utf-8"))
            self.assertTrue(agy_hooks["deny-dockingbird-clean-all"]["enabled"])
            agy_settings = json.loads(
                (home / ".gemini" / "antigravity-cli" / "settings.json").read_text(encoding="utf-8")
            )
            self.assertIn("command(claude)", agy_settings["permissions"]["allow"])
            self.assertIn("command(dockingbird clean --all)", agy_settings["permissions"]["deny"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
