#!/usr/bin/env python3
"""Check the customer docs against the exported GA audience lists (spec 036, contract S2).

    python3 .github/scripts/check_audiences.py

Reads docs/reference/audiences.toml (which holds only the GA allowlists, never
preview or plumbing names per spec 036 FR-2.2) and verifies:
1. Bidirectional parity between [commands].ga and docs/reference/commands.md:
   every GA command has a row, and every command row in commands.md is in [commands].ga.
2. Every `dockingbird <cmd>` entry in page front-matter `commands:` lists names a GA command.
3. Every `dockingbird <cmd>` invocation in fenced `bash`/`sh` blocks names a GA command
   (ignoring flags and explicitly documented custom-command examples).
4. Every shipped skill path (`skills/dockingbird-*`), shipped agent path
   (`agents/dockingbird-*.md`), and shipped role (`use = "dockingbird/<role>"` or
   `--use dockingbird/<role>`) across customer Markdown pages (including CHANGELOG.md)
   is in [skills].ga, [agents].ga, or [roles].ga.
5. Every concrete `--harness <tool>` value inside inline code spans or fenced code blocks
   is a GA harness (present in [commands].ga, i.e., `claude`, `codex` or `agy`).

Standard library only. Exits 0 when clean, 1 on any violation, 2 when required files cannot be read.
"""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIENCES = ROOT / "docs" / "reference" / "audiences.toml"
COMMANDS_MD = ROOT / "docs" / "reference" / "commands.md"
WALK = ("README.md", "CHANGELOG.md", "docs/", "examples/", "templates/")
# Skip planning notes and generated third-party notices.
SKIP_PREFIXES = ("docs/plan/", "docs/reference/third-party-notices.md")
# Immutable historical promoted stable-release snapshots (`docs/stable-notes/v*.md`)
# remain checked against the GA allowlists, with only explicitly retired historical
# roles/agents/aliases that were GA in those promoted releases allowed there.
HISTORICAL_STABLE_PREFIX = "docs/stable-notes/v"
HISTORICAL_STABLE_RETIRED_ROLES = frozenset(("hands",))
HISTORICAL_STABLE_RETIRED_AGENTS = frozenset(("dockingbird-hands",))
HISTORICAL_STABLE_RETIRED_HARNESSES = frozenset(("antigravity",))
# Global CLI flags documented in docs/reference/commands.md that are not subcommands.
GLOBAL_FLAGS = frozenset(("--home", "--json", "--verbose", "-h", "-v", "--help", "--version"))
GLOBAL_ALIASES = {"help": "--help", "version": "--version"}
# Harness CLI names supported at GA (intersected with [commands].ga at runtime).
KNOWN_GA_HARNESS_CANDIDATES = frozenset(("claude", "codex", "agy", "opencode"))
# Placeholders used in command/flag templates rather than concrete names.
PLACEHOLDER_WORDS = frozenset(("tool", "harness", "name", "role", "skill", "cmd", "command", "can", "is", "must", "takes", "sets"))
# Example user-defined custom commands added via `dockingbird config add` in guides/examples.
EXAMPLE_CUSTOM_COMMANDS = frozenset(("fixer", "notes", "review", "reviewer", "triage", "grader", "mycmd", "surf"))
# External non-dockingbird tools that appear in front-matter `commands:` lists.
EXTERNAL_FRONT_MATTER_TOOLS = frozenset(("uv", "docker", "git", "tailscale", "ssh", "gcloud", "curl", "psql"))

FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
SKILL_PATH_RE = re.compile(r"(?:^|[\s`\"'(/])(?:\.(?:agents|claude)/)?skills/(dockingbird-[a-z0-9-]+)(?![a-z0-9-])")
AGENT_PATH_RE = re.compile(r"(?:^|[\s`\"'(/])(?:\.(?:agents|claude)/)?agents/(dockingbird-[a-z0-9-]+)\.md(?![a-z0-9-])")
SHIPPED_ROLE_USE_RE = re.compile(r'(?:use\s*=\s*"|--use\s+)dockingbird/([a-z][a-z0-9-]+)')
HARNESS_FLAG_RE = re.compile(r"--harness(?:=|\s+)([a-zA-Z0-9_-]+)")
SHELL_SPLIT_RE = re.compile(r"&&|\|\||[;|]")
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
CMD_WORD_RE = re.compile(r"^[a-z][a-z0-9-]*$")


def parse_commands_table(text: str) -> set[str]:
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
                if token not in GLOBAL_FLAGS and CMD_WORD_RE.fullmatch(token):
                    found.add(token)
        for alias, flag in GLOBAL_ALIASES.items():
            if f"`{flag}`" in first:
                found.add(alias)
    return found


def parse_front_matter_commands(text: str) -> list[str]:
    """Extract the YAML front-matter `commands:` list (if present)."""
    if not text.startswith("---\n"):
        return []
    lines = text.split("\n")
    if "---" not in lines[1:]:
        return []
    end = lines.index("---", 1)
    commands: list[str] = []
    in_commands = False
    for line in lines[1:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("commands:"):
            rest = stripped[len("commands:"):].strip()
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                if inner:
                    for item in inner.split(","):
                        val = item.strip().strip("\"'")
                        if val:
                            commands.append(val)
                in_commands = False
            else:
                in_commands = True
            continue
        if in_commands:
            if line.startswith((" ", "\t")) and stripped.startswith("- "):
                val = stripped[2:].strip().strip("\"'")
                if val:
                    commands.append(val)
            else:
                in_commands = False
    return commands


def extract_code_regions(text: str) -> tuple[list[str], list[str]]:
    """Return (bash_lines, all_code_snippets) from fenced code blocks and inline backticks."""
    bash_lines: list[str] = []
    code_snippets: list[str] = []
    fence: str | None = None
    lang = ""
    for line in text.splitlines():
        match = FENCE_RE.match(line)
        if fence is None:
            if match:
                fence = match.group(1)
                words = match.group(2).strip().split()
                lang = words[0].lower() if words else ""
                continue
            for span in INLINE_CODE_RE.findall(line):
                code_snippets.append(span)
        else:
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence) and not match.group(2).strip():
                fence = None
                lang = ""
                continue
            code_snippets.append(line)
            if lang in ("bash", "sh", "shell", "zsh"):
                bash_lines.append(line)
    return bash_lines, code_snippets


def bash_subcommands(line: str) -> list[str]:
    """Extract `<subcommand>` tokens from `dockingbird ...` commands in a shell line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return []
    found: list[str] = []
    for piece in SHELL_SPLIT_RE.split(stripped):
        words = piece.strip().split()
        while words and ENV_ASSIGN_RE.match(words[0]):
            words = words[1:]
        if not words or words[0] != "dockingbird":
            continue
        idx = 1
        while idx < len(words) and words[idx].startswith("-"):
            idx += 2 if words[idx] == "--home" else 1
        if idx < len(words):
            word = words[idx].strip("\"'`")
            if CMD_WORD_RE.fullmatch(word):
                found.append(word)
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

    ga_commands = set(data.get("commands", {}).get("ga", []))
    ga_skills = set(data.get("skills", {}).get("ga", []))
    ga_agents = set(data.get("agents", {}).get("ga", []))
    ga_roles = set(data.get("roles", {}).get("ga", []))
    if not ga_commands:
        print("check_audiences.py: [commands].ga is missing or empty", file=sys.stderr)
        return 2

    ga_harnesses = ga_commands & KNOWN_GA_HARNESS_CANDIDATES
    ga_top_commands = {cmd.split()[0] for cmd in ga_commands}
    errors: list[str] = []

    # 1. Bidirectional commands.md parity with [commands].ga.
    documented = parse_commands_table(commands_text)
    for cmd in sorted(ga_top_commands - documented):
        errors.append(f"docs/reference/commands.md: missing row for GA command `{cmd}`")
    for cmd in sorted(documented - ga_top_commands):
        errors.append(f"docs/reference/commands.md: documents command `{cmd}` which is not in [commands].ga")

    # 2. Scan all customer Markdown files against the GA allowlists.
    files = iter_markdown_files()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")

        # 2a. Front-matter commands must name GA commands (skipping external tools and custom examples).
        for raw_cmd in parse_front_matter_commands(text):
            words = raw_cmd.split()
            if not words or words[0] in EXTERNAL_FRONT_MATTER_TOOLS:
                continue
            idx = 1 if words[0] == "dockingbird" else 0
            while idx < len(words) and words[idx].startswith("-"):
                idx += 2 if words[idx] == "--home" else 1
            if idx >= len(words):
                continue
            cmd_word = words[idx]
            if cmd_word not in ga_top_commands and cmd_word not in EXAMPLE_CUSTOM_COMMANDS:
                errors.append(f"{rel}: front matter lists non-GA command `{raw_cmd}`")

        # 2b. Shipped skills referenced by path must be in [skills].ga.
        for skill in sorted(set(SKILL_PATH_RE.findall(text))):
            if skill not in ga_skills:
                errors.append(f"{rel}: references skill path `skills/{skill}` not in [skills].ga")

        is_historical_stable = rel.startswith(HISTORICAL_STABLE_PREFIX)

        # 2c. Shipped agents referenced by path must be in [agents].ga.
        for agent in sorted(set(AGENT_PATH_RE.findall(text))):
            if agent not in ga_agents and not (is_historical_stable and agent in HISTORICAL_STABLE_RETIRED_AGENTS):
                errors.append(f"{rel}: references agent path `agents/{agent}.md` not in [agents].ga")

        # 2d. Shipped library roles (`use = "dockingbird/<role>"` or `--use dockingbird/<role>`) must be in [roles].ga.
        for role in sorted(set(SHIPPED_ROLE_USE_RE.findall(text))):
            if role not in ga_roles and role not in PLACEHOLDER_WORDS and not (is_historical_stable and role in HISTORICAL_STABLE_RETIRED_ROLES):
                errors.append(f"{rel}: references shipped role `dockingbird/{role}` not in [roles].ga")

        # 2e. Shell invocations and `--harness <tool>` flags in code must use GA commands/harnesses.
        bash_lines, code_snippets = extract_code_regions(text)
        if rel != "docs/troubleshooting.md":
            for line in bash_lines:
                for cmd in bash_subcommands(line):
                    if cmd not in ga_top_commands and cmd not in EXAMPLE_CUSTOM_COMMANDS:
                        errors.append(f"{rel}: bash snippet invokes `dockingbird {cmd}` not in [commands].ga")
            for snippet in code_snippets:
                for harness in sorted(set(HARNESS_FLAG_RE.findall(snippet))):
                    if harness.isupper() or harness.lower() in PLACEHOLDER_WORDS:
                        continue
                    if harness.lower() not in ga_harnesses and not (is_historical_stable and harness.lower() in HISTORICAL_STABLE_RETIRED_HARNESSES):
                        errors.append(f"{rel}: code passes `--harness {harness}` which is not a GA harness")

    for err in errors:
        print(f"error: {err}")
    print(f"ga_commands={len(ga_commands)} checked_pages={len(files)} errors={len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
