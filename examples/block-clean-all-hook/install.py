#!/usr/bin/env python3
"""Idempotent global installer for the Dockingbird `clean --all` safety hook.

Installs the PreToolUse safety hook and native deny/policy rules globally for
Claude Code, Codex, and Antigravity without overwriting any existing hooks,
settings, or permissions.

Usage:
    python3 examples/block-clean-all-hook/install.py            # all three harnesses
    python3 examples/block-clean-all-hook/install.py --claude   # Claude Code only
    python3 examples/block-clean-all-hook/install.py --codex    # Codex only
    python3 examples/block-clean-all-hook/install.py --agy      # Antigravity only
    python3 examples/block-clean-all-hook/install.py --check    # verify installed state
    python3 examples/block-clean-all-hook/install.py --dry-run  # preview changes only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOOK_SRC = HERE / "deny_dockingbird_clean_all.py"
RULES_SRC = HERE / "deny-dockingbird-clean-all.rules"

INSTALLED_SCRIPT_NAME = "deny-dockingbird-clean-all.py"
INSTALLED_RULES_NAME = "deny-dockingbird-clean-all.rules"
AGY_HOOK_KEY = "deny-dockingbird-clean-all"

CLAUDE_DENY_RULES = [
    "Bash(dockingbird clean --all*)",
    "Bash(dockingbird clean *--all*)",
    "Bash(dockingbird --home * clean --all*)",
    "Bash(dockingbird --home * clean *--all*)",
    "Bash(*dockingbird* clean *--all*)",
]

AGY_DENY_RULES = [
    "command(dockingbird clean --all)",
    "command(regex:dockingbird clean --all.*)",
    "command(regex:dockingbird clean .+ --all.*)",
    "command(regex:dockingbird --home .+ clean --all.*)",
    "command(regex:dockingbird --home=.+ clean --all.*)",
    "command(regex:dockingbird --home .+ clean .+ --all.*)",
    "command(regex:.*dockingbird.*clean.*--all.*)",
]

PYTHON_BIN = "/usr/bin/python3"


def _atomic_write_text(path: Path, text: str, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _install_file(src: Path, dst: Path, executable: bool, dry_run: bool) -> bool:
    src_bytes = src.read_bytes()
    changed = not dst.exists() or dst.read_bytes() != src_bytes
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if changed:
            tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
            tmp.write_bytes(src_bytes)
            os.replace(tmp, dst)
        if executable:
            mode = dst.stat().st_mode
            dst.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return changed


def _load_json(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _has_hook_command(entries: list, command_needle: str) -> bool:
    for group in entries:
        if not isinstance(group, dict):
            continue
        for h in group.get("hooks") or []:
            if isinstance(h, dict) and command_needle in str(h.get("command") or ""):
                return True
    return False


def _merge_unique(existing: list, additions: list[str]) -> tuple[list, bool]:
    out = list(existing)
    changed = False
    for item in additions:
        if item not in out:
            out.append(item)
            changed = True
    return out, changed


def _ensure_codex_features_hooks(config_path: Path, dry_run: bool) -> bool:
    """Ensure `hooks = true` is present under `[features]` in `~/.codex/config.toml`."""
    if not config_path.exists():
        _atomic_write_text(config_path, "[features]\nhooks = true\n", dry_run)
        return True
    text = config_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    in_features = False
    features_idx = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_features = stripped == "[features]"
            if in_features:
                features_idx = idx
            continue
        if in_features:
            if stripped.startswith("hooks") and "=" in stripped:
                key, val = [p.strip() for p in stripped.split("=", 1)]
                if key == "hooks":
                    if val.split("#", 1)[0].strip() == "true":
                        return False
                    lines[idx] = "hooks = true"
                    _atomic_write_text(config_path, "\n".join(lines) + "\n", dry_run)
                    return True
    if features_idx is not None:
        lines.insert(features_idx + 1, "hooks = true")
        _atomic_write_text(config_path, "\n".join(lines) + "\n", dry_run)
    else:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        _atomic_write_text(config_path, f"{text}{sep}\n[features]\nhooks = true\n", dry_run)
    return True


def install_claude(home: Path, dry_run: bool) -> list[str]:
    notes: list[str] = []
    claude_dir = home / ".claude"
    hook_dst = claude_dir / "hooks" / INSTALLED_SCRIPT_NAME
    if _install_file(HOOK_SRC, hook_dst, executable=True, dry_run=dry_run):
        notes.append(f"installed {hook_dst}")

    settings_path = claude_dir / "settings.json"
    data = _load_json(settings_path)
    changed = False

    hooks = data.setdefault("hooks", {})
    pre_list = hooks.setdefault("PreToolUse", [])
    hook_cmd = f"{PYTHON_BIN} -I {hook_dst}"
    if not _has_hook_command(pre_list, INSTALLED_SCRIPT_NAME):
        pre_list.append(
            {
                "matcher": "Bash",
                "hooks": [
                    {
                        "type": "command",
                        "command": hook_cmd,
                        "timeout": 10,
                    }
                ],
            }
        )
        changed = True
        notes.append(f"added PreToolUse Bash hook to {settings_path}")

    perms = data.setdefault("permissions", {})
    deny_list = perms.get("deny") or []
    merged_deny, deny_changed = _merge_unique(deny_list, CLAUDE_DENY_RULES)
    if deny_changed:
        perms["deny"] = merged_deny
        changed = True
        notes.append(f"added {len(CLAUDE_DENY_RULES)} deny rules to {settings_path}")

    if changed:
        _atomic_write_text(settings_path, json.dumps(data, indent=2) + "\n", dry_run)
    return notes or ["already installed"]


def install_codex(home: Path, dry_run: bool) -> list[str]:
    notes: list[str] = []
    codex_dir = home / ".codex"
    hook_dst = codex_dir / "hooks" / INSTALLED_SCRIPT_NAME
    if _install_file(HOOK_SRC, hook_dst, executable=True, dry_run=dry_run):
        notes.append(f"installed {hook_dst}")

    rules_dst = codex_dir / "rules" / INSTALLED_RULES_NAME
    if _install_file(RULES_SRC, rules_dst, executable=False, dry_run=dry_run):
        notes.append(f"installed {rules_dst}")

    hooks_path = codex_dir / "hooks.json"
    data = _load_json(hooks_path)
    hooks = data.setdefault("hooks", {})
    pre_list = hooks.setdefault("PreToolUse", [])
    hook_cmd = f"{PYTHON_BIN} -I {hook_dst}"
    if not _has_hook_command(pre_list, INSTALLED_SCRIPT_NAME):
        pre_list.append(
            {
                "matcher": "Bash",
                "hooks": [
                    {
                        "type": "command",
                        "command": hook_cmd,
                        "timeout": 10,
                        "statusMessage": "Blocking dockingbird clean --all",
                    }
                ],
            }
        )
        _atomic_write_text(hooks_path, json.dumps(data, indent=2) + "\n", dry_run)
        notes.append(f"added PreToolUse Bash hook to {hooks_path}")

    config_path = codex_dir / "config.toml"
    if _ensure_codex_features_hooks(config_path, dry_run=dry_run):
        notes.append(f"enabled [features] hooks = true in {config_path}")

    return notes or ["already installed"]


def install_antigravity(home: Path, dry_run: bool) -> list[str]:
    notes: list[str] = []
    gemini_cfg = home / ".gemini" / "config"
    hook_dst = gemini_cfg / "scripts" / INSTALLED_SCRIPT_NAME
    if _install_file(HOOK_SRC, hook_dst, executable=True, dry_run=dry_run):
        notes.append(f"installed {hook_dst}")

    hooks_path = gemini_cfg / "hooks.json"
    hooks_data = _load_json(hooks_path)
    expected_entry = {
        "enabled": True,
        "PreToolUse": [
            {
                "matcher": "run_command",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{PYTHON_BIN} ./scripts/{INSTALLED_SCRIPT_NAME}",
                        "timeout": 10,
                    }
                ],
            }
        ],
    }
    if hooks_data.get(AGY_HOOK_KEY) != expected_entry:
        hooks_data[AGY_HOOK_KEY] = expected_entry
        _atomic_write_text(hooks_path, json.dumps(hooks_data, indent=2) + "\n", dry_run)
        notes.append(f"configured {AGY_HOOK_KEY} in {hooks_path}")

    cli_settings = home / ".gemini" / "antigravity-cli" / "settings.json"
    if cli_settings.exists() or cli_settings.parent.exists():
        sdata = _load_json(cli_settings)
        perms = sdata.setdefault("permissions", {})
        deny_list = perms.get("deny") or []
        merged_deny, deny_changed = _merge_unique(deny_list, AGY_DENY_RULES)
        if deny_changed:
            perms["deny"] = merged_deny
            _atomic_write_text(cli_settings, json.dumps(sdata, indent=2) + "\n", dry_run)
            notes.append(f"added {len(AGY_DENY_RULES)} deny rules to {cli_settings}")

    return notes or ["already installed"]


def check_installed(home: Path, targets: set[str]) -> int:
    failures: list[str] = []
    if "claude" in targets:
        hook_p = home / ".claude" / "hooks" / INSTALLED_SCRIPT_NAME
        settings_p = home / ".claude" / "settings.json"
        if not hook_p.exists():
            failures.append(f"claude: missing {hook_p}")
        data = _load_json(settings_p)
        if not _has_hook_command((data.get("hooks") or {}).get("PreToolUse") or [], INSTALLED_SCRIPT_NAME):
            failures.append(f"claude: hook not registered in {settings_p}")
        deny = (data.get("permissions") or {}).get("deny") or []
        if not all(r in deny for r in CLAUDE_DENY_RULES):
            failures.append(f"claude: missing deny rules in {settings_p}")

    if "codex" in targets:
        hook_p = home / ".codex" / "hooks" / INSTALLED_SCRIPT_NAME
        rules_p = home / ".codex" / "rules" / INSTALLED_RULES_NAME
        hooks_json = home / ".codex" / "hooks.json"
        if not hook_p.exists():
            failures.append(f"codex: missing {hook_p}")
        if not rules_p.exists():
            failures.append(f"codex: missing {rules_p}")
        data = _load_json(hooks_json)
        if not _has_hook_command((data.get("hooks") or {}).get("PreToolUse") or [], INSTALLED_SCRIPT_NAME):
            failures.append(f"codex: hook not registered in {hooks_json}")

    if "agy" in targets:
        hook_p = home / ".gemini" / "config" / "scripts" / INSTALLED_SCRIPT_NAME
        hooks_json = home / ".gemini" / "config" / "hooks.json"
        if not hook_p.exists():
            failures.append(f"antigravity: missing {hook_p}")
        data = _load_json(hooks_json)
        if AGY_HOOK_KEY not in data or not data[AGY_HOOK_KEY].get("enabled", True):
            failures.append(f"antigravity: {AGY_HOOK_KEY} missing or disabled in {hooks_json}")
        cli_settings = home / ".gemini" / "antigravity-cli" / "settings.json"
        if cli_settings.exists():
            sdata = _load_json(cli_settings)
            deny = (sdata.get("permissions") or {}).get("deny") or []
            if not all(r in deny for r in AGY_DENY_RULES):
                failures.append(f"antigravity: missing deny rules in {cli_settings}")

    if failures:
        for line in failures:
            print(f"MISSING: {line}", file=sys.stderr)
        return 1
    print(f"OK: Dockingbird clean --all safety hook verified for {', '.join(sorted(targets))} under {home}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the Dockingbird clean --all safety hook globally.")
    parser.add_argument("--claude", action="store_true", help="Install for Claude Code (~/.claude).")
    parser.add_argument("--codex", action="store_true", help="Install for Codex (~/.codex).")
    parser.add_argument("--agy", "--antigravity", dest="agy", action="store_true", help="Install for Antigravity (~/.gemini).")
    parser.add_argument("--home-dir", type=Path, default=Path.home(), help="Target user home directory (default: ~).")
    parser.add_argument("--dry-run", action="store_true", help="Report actions without modifying files.")
    parser.add_argument("--check", action="store_true", help="Verify installation and exit 0 if complete, 1 otherwise.")
    args = parser.parse_args(argv)

    targets: set[str] = set()
    if args.claude:
        targets.add("claude")
    if args.codex:
        targets.add("codex")
    if args.agy:
        targets.add("agy")
    if not targets:
        targets = {"claude", "codex", "agy"}

    home = args.home_dir.expanduser().resolve()
    if args.check:
        return check_installed(home, targets)

    prefix = "[dry-run] " if args.dry_run else ""
    if "claude" in targets:
        print(f"{prefix}claude: " + "; ".join(install_claude(home, args.dry_run)))
    if "codex" in targets:
        print(f"{prefix}codex: " + "; ".join(install_codex(home, args.dry_run)))
    if "agy" in targets:
        print(f"{prefix}antigravity: " + "; ".join(install_antigravity(home, args.dry_run)))

    if not args.dry_run:
        return check_installed(home, targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
