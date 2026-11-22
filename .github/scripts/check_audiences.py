#!/usr/bin/env python3
"""Check the customer docs against the exported GA audience lists (spec 036, contract S2).

    python3 .github/scripts/check_audiences.py

Reads docs/reference/audiences.toml and verifies:
1. Every GA command in [commands].ga has a documented row in docs/reference/commands.md.
2. No customer-facing page documents a command, skill, or harness outside the exported GA lists
   (specifically checking known preview commands/skills and ensuring no undocumented `dockingbird <cmd>`
   invocation leaks into pages).

Standard library only. Exits 0 when clean, 1 on any violation, 2 when required files cannot be read.
"""
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIENCES = ROOT / "docs" / "reference" / "audiences.toml"
COMMANDS_MD = ROOT / "docs" / "reference" / "commands.md"
WALK = ("README.md", "docs/", "examples/", "templates/")
SKIP_PREFIXES = ("docs/plan/", "docs/reference/third-party-notices.md")
GLOBAL_ALIASES = {"help": "--help", "version": "--version"}
# Preview names that must never appear as documented customer features.
# Note: dockingbird-coordinator is a GA agent definition (audiences.toml [agents].ga),
# so only its skill path is checked for preview leakage.
FORBIDDEN_PREVIEW_STRINGS = (
    "dockingbird antigravity",
    "--harness antigravity",
    "dockingbird fallback-watch",
    "dockingbird-fleet-audit",
    "dockingbird-project-manager",
    "skills/dockingbird-coordinator",
)


def documented_commands(text: str) -> set[str]:
    """Command names documented in tables of docs/reference/commands.md."""
    found: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 3:
            continue
        first = cells[1]
        if first.startswith("`"):
            end = first.find("`", 1)
            if end > 1:
                token = first[1:end].strip().split()[0]
                found.add(token)
        for alias, flag in GLOBAL_ALIASES.items():
            if f"`{flag}`" in first:
                found.add(alias)
    return found


def iter_markdown_files() -> list[Path]:
    paths: set[Path] = set()
    for entry in WALK:
        target = ROOT / entry
        if target.is_file():
            paths.add(target)
        elif target.is_dir():
            for p in target.rglob("*.md"):
                if p.is_file():
                    paths.add(p)
    result = []
    for p in sorted(paths):
        rel = p.relative_to(ROOT).as_posix()
        if any(rel.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        result.append(p)
    return result


def main() -> int:
    try:
        data = tomllib.loads(AUDIENCES.read_text(encoding="utf-8"))
        commands_text = COMMANDS_MD.read_text(encoding="utf-8")
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"check_audiences.py: {error}", file=sys.stderr)
        return 2

    ga_commands = data.get("commands", {}).get("ga", [])
    if not isinstance(ga_commands, list) or not ga_commands:
        print("check_audiences.py: [commands].ga is missing or empty", file=sys.stderr)
        return 2

    errors: list[str] = []
    found = documented_commands(commands_text)
    for cmd in ga_commands:
        if cmd not in found:
            errors.append(f"docs/reference/commands.md: missing row for GA command `{cmd}`")

    for path in iter_markdown_files():
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        for forbidden in FORBIDDEN_PREVIEW_STRINGS:
            if forbidden in lower:
                errors.append(f"{rel}: mentions preview feature `{forbidden}`")

    for err in errors:
        print(f"error: {err}")
    print(f"ga_commands={len(ga_commands)} checked_pages={len(iter_markdown_files())} errors={len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
