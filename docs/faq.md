---
title: Frequently asked questions
summary: Sixteen first-week questions, each answered in three lines with one link to the page that holds the detail.
audience: first-day
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../llms.txt).

# Frequently asked questions

Sixteen questions, three lines each. The questions cover the prerequisites and the key, what the agent sees, sync, two agents on one branch, a shared key, the slow first start, a closed lid, Claude Code against Codex and Antigravity, support, a new laptop, personal non-commercial use and sign-up, offline use, the GUI, searching or asking the docs from the CLI, and using the containerized browser from an external host agent. The last line of each answer is a link.

## What do I need: Mac or Linux, Docker, uv, git, disk?
You need an Apple silicon Mac or arm64 Linux, Docker Desktop (Docker Engine with buildx on Linux), uv, and git at `/usr/bin/git`.
Intel Macs, x86 Linux and Windows are not supported. The first run downloads about 1 GB once and takes about 5 minutes.
See [prerequisites](getting-started/prerequisites.md).

## Where does the key go, and how do I know the install worked?
The key goes to uv through the environment variable `UV_INDEX_ZEUSFYI_PASSWORD`, then to `dockingbird license activate`, which asks for it hidden.
The install worked when `dockingbird --version` prints a version and activation prints `This computer is activated:`.
See [install](getting-started/install.md).

## What does the agent see of my computer and my repo?
Each agent runs in its own container, on its own copy of your last commit. It never sees your uncommitted edits.
A connection you name is the only way a folder, a database or a secret reaches it.
See [the security model](concepts/security-model.md).

## Where are the agent's changes, and what if we both committed?
The agents' work reaches you only as commits, when you run `dockingbird sync`.
`sync` never rewrites history and keeps your uncommitted edits. When both sides have new commits, it offers a merge.
See [the sync model](concepts/sync-model.md).

## Can two agents work on one branch at once?
Yes. Each agent has its own copy of your branch, so two agents never overwrite each other's files.
Start each with `dockingbird claude` or `dockingbird codex` in its own terminal, or with `dockingbird start` for a task on the bus.
See [the sync model](concepts/sync-model.md).

## Can my colleague use my key?
No. A seat is one person, who may link up to three computers simultaneously, so a colleague needs a seat of their own.
A fourth computer on a one-seat license is refused at activation (`LICENSE_SEATS_FULL` / `SEATS_FULL`) naming the 3 linked computers so you can release one with `dockingbird license activations --release ID` or from [Dockingbird Account](https://dockingbird.zeus.fyi/account/), and the CLI keeps your key hidden.
See [what a seat is](guides/licensing.md#what-a-seat-is).

## Why is the first start slow, and how much disk does it take?
The first start builds Dockingbird's image on your computer, about 1 GB of downloads and about 5 minutes, once.
Each agent's copy holds your repo's history, and `dockingbird clean` frees the copies you no longer need.
See [first run](getting-started/first-run.md).

## What happens when I close the lid or lose the network?
Closing the terminal leaves the agent working, and a bare `dockingbird claude` in that repo reconnects to it.
When Docker Desktop was asleep, the screen shows `Waking Docker ...` and the command goes on once Docker answers.
See [the daily loop](guides/daily-loop.md).

## Claude Code, Codex or Antigravity (Gemini), and how do I pick the model?
Run `dockingbird claude` for Claude Code, `dockingbird codex` for Codex, or `dockingbird agy` for Antigravity (Gemini). Each signs in once inside its container (or uses an API key, or Google Cloud ADC for Antigravity).
`dockingbird set NAME --model MODEL --effort LEVEL` changes the model and effort of a running agent.
See [Claude Code, Codex and Antigravity](concepts/claude-code-and-codex.md).

## Something failed: where do I ask, and what do I send?
Every message says what to do next, and the [catalogue](troubleshooting.md) lists them all by id.
To ask for help, send `dockingbird --version`, the output of `dockingbird status --json` and the message id.
See [SUPPORT.md](../SUPPORT.md).

## How do I move to a new laptop?
Free the old computer's seat with `dockingbird license deactivate`, or with `dockingbird license activations --release ID` if it is lost.
Then install Dockingbird on the new laptop and run `dockingbird license activate`.
See [move your seat](../examples/move-your-seat/README.md).

## Is Dockingbird free for personal use, and how do I get a key?
Yes. A Personal license is free indefinitely for individual, non-commercial use on up to three computers.
Open [Dockingbird Account](https://dockingbird.zeus.fyi/account/), enter your email address, verify it with the eight-digit sign-in code, and choose **Email my license key**. Use the key in the second email to install and activate Dockingbird.
See [install](getting-started/install.md).

## What happens when the computer is offline or the term ends?
Personal licenses have no end date. Each linked computer checks in to refresh its offline lease. Run `dockingbird license status` offline to see when that lease ends.
Licensing is enforced (`zeusfyi-license 0.1.6`): a revoked, suspended, or expired (past grace) license refuses new agent starts (`LICENSE_REFUSED`) and cannot download updates or the GUI, while `sync`, `stop`, `clean`, `status`, `results`, `read`, `inbox`, `serve`, `update`, `login`, `ui`, and running agents are never gated so you always keep access to your work.
See [offline behavior](guides/licensing.md#offline-behavior-and-day-counts).

## Is there a GUI?
Yes. After `dockingbird license activate`, run `dockingbird ui --install` to download the pinned `dockingbird-gui` (`0.1.27`) and its legal/checksum files over HTTPS from `https://license.zeus.fyi/gui/<version>/` (SHA-256 verified), then `dockingbird ui` opens one window with a tab for each agent and your inbox beside them.
It runs on Apple silicon Macs and arm64 Linux, and `dockingbird update` keeps it current automatically on macOS.
See [the GUI](guides/gui.md).

## How do I search the docs or ask a question from the CLI?
Run `dockingbird docs "query"` to search Dockingbird's bundled documentation offline, or `dockingbird ask "how do I ..."` to synthesize a concise answer grounded in the bundled docs with path and anchor citations (`--offline` skips synthesis and prints the retrieved sections directly).
Container agents on the bus get the same bundled index through the `bus_docs` MCP tool.
See [search the docs](search.md).

## Can an external agent running on my Mac outside Dockingbird use the containerized full browser without an agent container?
Yes. Configure your host agent (Claude Code, Codex, Antigravity, OpenCode, or any MCP client) with `{"command": "dockingbird", "args": ["browser", "mcp"]}` to get all 11 Chrome `browser_*` tools over stdio with real X11 human-like input and zero agent container.
By default `browser mcp` lazily starts an ephemeral Chrome sidecar on `browser_open` and tears it down on `browser_release` or stdio EOF; pass `--as NAME` to attach to a persistent browser started with `dockingbird browser start --as NAME` (and watch it live with `dockingbird browser watch NAME`).
See [use the containerized browser from an external host agent](guides/standalone-browser.md).
