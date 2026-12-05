---
title: Search the docs
summary: Search these docs offline with dockingbird docs, dockingbird ask, or search/search.py, and see how results are ranked.
audience: daily
commands: [docs, ask]
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../llms.txt).

# Search the docs

Dockingbird bundles this documentation index inside the installed package so you and your agents can search offline with `dockingbird docs`, ask grounded natural-language questions with `dockingbird ask`, or run `search/search.py` directly from a clone.

## From the command line

When Dockingbird is installed, run `dockingbird docs` or `dockingbird ask` from any directory with no clone or network required:

```bash
dockingbird docs "trust"
dockingbird ask "how do I mark a checkout untrusted?"
dockingbird ask --offline how do I pass files to an agent
dockingbird ask --provider claude "how does bus_wait filter messages"
```

- **`dockingbird docs`** prints the full top matching section plus related matches (`--list` prints ranked summaries instead; `--json` or global `dockingbird --json docs ...` prints structured JSON). `--top N` takes `1` to `20` (default `5`), `--audience NAME` boosts sections for one reader (`first-day`, `daily`, `integrator`, `team-admin`), and `--section PATH#ANCHOR` prints one section directly. Pass `--` before a flag query (for example, `dockingbird docs -- --json`) so Dockingbird does not parse it as a CLI flag.
- **`dockingbird ask`** retrieves the top matching sections from the bundled documentation index (`--top N` takes `1` to `12`, default `6`) and synthesizes a concise answer citing `path#anchor`.
  - **Provider selection (`--provider NAME`):** defaults to `auto`, which checks configured API key + model environment variables (`ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` + `ANTHROPIC_MODEL`, `OPENAI_API_KEY` + `OPENAI_MODEL`, or `GEMINI_API_KEY` / `GOOGLE_API_KEY` + `GEMINI_MODEL`, honoring `*_BASE_URL` and Claude settings), then falls back to a logged-in local CLI (`claude`, `codex`, or `agy` run in an isolated temp directory), and finally falls back cleanly to printing the grounded offline sections when no provider succeeds.
  - **Explicit providers & overrides:** `--provider` accepts `auto`, `anthropic`, `openai`, `gemini`, `claude`, `codex`, or `agy`. Explicit `--provider <name>` fails cleanly with exit 1 instead of silently switching providers. `--model NAME` overrides the model and `--base-url URL` targets an HTTPS or loopback gateway URL (both require `--provider NAME`).
  - **Offline & JSON modes:** `--offline` skips synthesis and prints the grounded sections directly with zero network calls; `--json` outputs structured JSON for scripts and agents.
- **Container agents (`bus_docs`):** Container agents on the bus get the same bundled index through the read-only `bus_docs` MCP tool (`query` or `section`, `audience`, `top`, `include_text`), bounded to MCP response limits.

## Before you start (search/search.py from a clone)

- `python3 --version` must print 3.9 or a later version.
- Run the command from the root of a clone of this repository, where the `search/` folder is.

## Search from a clone

```bash
python3 search/search.py "trust" --top 1
```

```text
1. docs/guides/trust-and-repo-settings.md#1-mark-a-checkout-untrusted  score 55.21
   Trust and repo settings > 1. Mark a checkout untrusted
   dockingbird trust --off
```

| Line | What it shows |
|---|---|
| 1 | the rank, the page with the section's anchor, the score, and `(phrase)` when the section holds the whole query |
| 2 | the heading path, from the page title down to the section |
| 3 | the section's first line, cut at 160 characters |

Open the page at the anchor to read the whole section, or pass `--format full` to print the top section right in your terminal. Flags work as queries too, so `python3 search/search.py --json` lists every section that uses `--json`.

| Option | What it does |
|---|---|
| `--top N` | prints N sections instead of 10 |
| `--audience NAME` | doubles the score of sections for one reader: `first-day`, `daily`, `integrator` or `team-admin` |
| `--format list\|full\|json` | `list` (default) prints ranked titles and first lines; `full` prints the complete top section plus related matches; `json` prints structured records with full section text |
| `--section PATH#ANCHOR` | prints one whole section directly (for example `docs/guides/reliable-messages.md#1-mark-a-message`), with no search |
| `--index PATH` | reads another `index.json.gz`, with its `chunks.jsonl` or `chunks.jsonl.gz` in the same folder |

| Exit status | Meaning |
|---|---|
| 0 | at least one section matched |
| 1 | no section matched, and the command printed `no results` |
| 2 | an option is wrong or an index file is missing, and the message names it |

## The files the build writes

A workflow runs `.github/scripts/build_index.py` on every push to `main` and commits what it writes.
A rebuild overwrites these files, so change the pages and leave the files to the build.

| File | What it holds | Who reads it |
|---|---|---|
| [llms.txt](../llms.txt) | one line per page with its summary, in reading order, under Start here, Concepts, Guides and the rest | a coding agent on its first read |
| [docs/manifest.json](manifest.json) | one record per page: path, title, summary, audience, the commands it shows and the message ids it names | a script or an agent that picks pages by audience, command or id |
| `search/index.json.gz` | the word counts of each section, field by field | `search/search.py` |
| `search/chunks.jsonl` | one line per section: page, heading path, anchor, text, commands, flags, ids, tool names, audience, first sentence | `search/search.py`, and any tool that wants the text |
| `docs/troubleshooting/<area>.md` | ten index pages, each message id of one area with the line saying when it appears | a reader who knows the area but not the id |
| `search/search.py` | the search command, copied from `.github/scripts/` | you |

The build exits 1 and the workflow commits nothing when a page breaks a rule.
It checks for missing front matter, links to missing files, unclosed code fences and ids the catalogue lacks.
The file `search/queries.txt` pairs 94 queries with the page each one must find.
The workflow fails when one of those pages drops out of its query's top 3.

## How the search ranks

1. A word the docs never use becomes the closest word they do use, at most two letters off (without overwriting valid inflections whose stem is already indexed). The output prints each correction on its own line, above the results.
2. A section that holds a query of three or more words, word for word, comes first. A line copied from the screen therefore lands on its message's entry.
3. A message id, an MCP tool name, and a command or flag shown in a `bash` block score five times a plain word. A word in a heading scores twice a word in the text.
4. A flag keeps its dashes and a tool name keeps its underscores, so each stays one word. Ids also split at `_`, so `completion already` finds `COMPLETION_ALREADY`.
5. A command counts by its subcommand, so `trust` finds every section whose `bash` block runs `dockingbird trust`.
6. Natural-language questions down-weight common question stop words when content words are present, match morphological siblings (such as `requires` / `required` / `requiring` and `reply` / `replies`) in prose, and automatically match compound flags or tool names whose stemmed parts all appear in the question (so asking about a message that requires a reply finds `--reply-required` and `reply_required`).
7. When the query names a message id, that id's entry in the [catalogue](troubleshooting.md) ranks above every guide. Words that spell an id with spaces count as naming it. Otherwise the guides and the other pages rank above the catalogue.
8. With `--audience`, sections written for that reader score twice as high as the rest.
9. Equal scores follow the reading order of `manifest.json`, from getting started to reference.

A long section cut into several parts appears once in the results, at its best part; `--format full`, `--format json` and `--section` rejoin all parts of the section in order.
