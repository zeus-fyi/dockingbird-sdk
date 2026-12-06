---
title: Commands
summary: Every command a customer can type, with its arguments, one line of purpose, its exit statuses and the guide that explains it.
audience: daily
commands:
  - dockingbird claude
  - dockingbird codex
  - dockingbird agy
  - dockingbird opencode
  - dockingbird status
  - dockingbird sync
  - dockingbird stop
  - dockingbird init
  - dockingbird login
  - dockingbird logout
  - dockingbird trust
  - dockingbird egress
  - dockingbird env
  - dockingbird homes
  - dockingbird start
  - dockingbird harbor
  - dockingbird send
  - dockingbird expect
  - dockingbird inbox
  - dockingbird read
  - dockingbird questions
  - dockingbird answer
  - dockingbird wait
  - dockingbird results
  - dockingbird search
  - dockingbird docs
  - dockingbird ask
  - dockingbird set
  - dockingbird swarm
  - dockingbird license
  - dockingbird update
  - dockingbird pin
  - dockingbird clean
  - dockingbird completion
  - dockingbird fleet
  - dockingbird cp
  - dockingbird node
  - dockingbird org
  - dockingbird work
  - dockingbird inspect swarm
  - dockingbird inspect capabilities|instances|config
  - dockingbird repo release
  - dockingbird connect
  - dockingbird connections
  - dockingbird revoke
  - dockingbird disconnect
  - dockingbird serve
  - dockingbird watch
  - dockingbird browser
  - dockingbird config
  - dockingbird mcp
  - dockingbird ui
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Commands

Each table lists the commands of one group with their arguments, one line of purpose, the exit statuses they end with and the page that explains them.
Statuses 0, 1 and 2 are on every command, and [exit-codes.md](integration/exit-codes.md) explains 69, 77, 78 and the tool's own.
`dockingbird COMMAND -h` prints the same arguments from the installed release, and the commands that `dockingbird -h` leaves out, such as `expect`, `fleet`, `work` and `inspect`, are included here.

## Global options

| Option | Where it goes | What it does |
|---|---|---|
| `--json` | before the command | prints every message as one line of JSON, an envelope; see [json.md](integration/json.md) |
| `--verbose` | before the command | adds ids, codes, paths and timings, and shows each message's id in brackets such as `[NOTHING_NEEDS_YOU]` |
| `--home NAME` | before the command | runs in the home `homes/NAME` of the default home; refused with exit 2 when `DOCKINGBIRD_HOME` is also set; see [home-layout.md](files/home-layout.md) |
| `-h`, `--help` | alone, or after any command | prints the help; under `--json` it is an envelope whose `id` is `HELP` |
| `-v`, `--version` | alone | prints the versions of Dockingbird, Claude Code and Codex, and marks a pinned one (`--json` also includes `antigravity`) |

For `claude`, `codex`, `agy` and `opencode` the global options go before the tool's name, as in `dockingbird --verbose claude`, because everything after it belongs to the tool.
After a command, `--home NAME` belongs to `--host` on `status`, `swarm` and `inspect`, and names a home of that host.

## Everyday

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `claude` | `[--as NAME] [--new] [--egress MODE] [--cpus N] [--memory SIZE] [--no-toolchain] [--no-deps] [--agent-md PATH] [--claude-md PATH] [--skills PATHS] [--harness-config PATH] [-- TOOL ARGS]` | starts Claude Code on this repo in its own container, picks up kept work, or reconnects to a running agent | the tool's own, 1, 2 | [daily-loop.md](../guides/daily-loop.md) |
| `codex` | the same as `claude`; `--claude-md` is refused | starts Codex on this repo in its own container, picks up kept work, or reconnects to a running agent | the tool's own, 1, 2 | [daily-loop.md](../guides/daily-loop.md) |
| `agy` | the same as `claude`; `--claude-md` is refused | starts Antigravity (`agy` / Gemini) on this repo in its own container, picks up kept work, or reconnects to a running agent (`antigravity` is also accepted as a legacy alias) | the tool's own, 1, 2 | [daily-loop.md](../guides/daily-loop.md) |
| `opencode` | `[--as NAME] [--new] [--egress MODE] [--cpus N] [--memory SIZE] [--no-toolchain] [--no-deps] [--agent-md PATH] [--skills PATHS] [--] --model PROVIDER/MODEL`; `--harness-config` and `--compact-at` are refused | starts OpenCode on this repo in its own container, picks up kept work, or reconnects to a running agent; the model after `--` is `PROVIDER/MODEL`, with an optional `#low`, `#medium` or `#high` effort | the tool's own, 1, 2 | [daily-loop.md](../guides/daily-loop.md), [claude-code-and-codex.md](../concepts/claude-code-and-codex.md) |
| `status` | `[NAME] [--host NAME] [--home NAME]` | shows who works on what, what was shared today and what needs you; with a name, one agent; reads only | 0, 1, 2 | [daily-loop.md](../guides/daily-loop.md) |
| `sync` | `[--accept COMMIT] [--let-go]` | takes the agents' commits on your branch and sends yours; `--accept` resumes after a pause, `--let-go` makes your branch the one after you refused a deleted branch's commits | 0, 1, 2 | [daily-loop.md](../guides/daily-loop.md) |
| `stop` | `[NAME ...] [--for-pickup] [--yes]` | stops the named agents, or every agent and Dockingbird itself; nothing is lost; `--for-pickup` keeps an agent's `/tmp` and `/var/tmp` for its next pick-up by name | 0, 1, 2 | [daily-loop.md](../guides/daily-loop.md), [updates.md](../guides/updates.md) |
| `init` | `[--project SLUG] [--check] [--force] [--no-register]` | makes this repo ready: the project file, rules, an example swarm, skills and agent definitions; `--check` writes nothing and exits 1 when files are not this release's | 0, 1, 2 | [first-run.md](../getting-started/first-run.md) |
| `login` | `TOOL [--here] [--api-key [--base-url URL]]`, `claude --oauth-token - [--base-url URL]`, `codex --auth-json -`, `agy --adc -`, `opencode --provider NAME --api-key` | signs in again or as someone else; TOOL is `claude`, `codex`, `agy` or `opencode` (`antigravity` is also accepted; `--base-url` is Claude and Codex only; OpenCode takes a per-provider API key only, with no `--here`); the last login wins | 0, 1, 2 | [sign-in-and-api-keys.md](../guides/sign-in-and-api-keys.md) |
| `logout` | `TOOL`, `opencode [--provider NAME]` | signs the tool out and removes its saved API key; `logout opencode --provider NAME` removes one provider's key and `logout opencode` removes every OpenCode key; your own sign-ins are untouched | 0, 1, 2 | [sign-in-and-api-keys.md](../guides/sign-in-and-api-keys.md) |
| `trust` | `[PATH] [--off] [--forget]` | marks a repo trusted, or with `--off` keeps its own settings, hooks and MCP servers off on this computer; `--forget` is `--off` | 0, 1, 2 | [trust-and-repo-settings.md](../guides/trust-and-repo-settings.md) |
| `egress` | `[MODE] [--allow ENTRY]...`, `--reset` | shows or sets what new agents may reach: `allowlist`, `models`, `none` or `full` | 0, 1, 2 | [egress-and-network.md](../guides/egress-and-network.md) |
| `env` | none | shows the toolchain the repo's agents get | 0, 1, 2 | [toolchains.md](../guides/toolchains.md) |
| `env install` | none | installs those versions now, so a start waits for none | 0, 1, 2 | [toolchains.md](../guides/toolchains.md) |
| `env lock` | none | writes each version into the repo's `mise.toml` and locks it in `mise.lock` | 0, 1, 2 | [toolchains.md](../guides/toolchains.md) |
| `env use` | `TOOL VERSION` | writes one version into `mise.toml`; agents started from now get it | 0, 1, 2 | [toolchains.md](../guides/toolchains.md) |
| `homes` | none | lists every Dockingbird home on this computer, one line each; reads only | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `docs` | `[--list] [--top N] [--audience NAME] QUERY...`, `--section PATH#ANCHOR` | searches Dockingbird's bundled documentation offline and prints the full top section or a named section | 0, 1, 2 | [search.md](../search.md) |
| `ask` | `[--top N] [--audience NAME] [--provider NAME] [--model NAME] [--base-url URL] [--offline] QUESTION...` | retrieves the top grounded documentation sections and synthesizes a cited answer, falling back offline | 0, 1, 2 | [search.md](../search.md) |

## Agents

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `start` | `[TASK] [--command NAME] [--use ROLE] [--terminal] [--bus] [--no-screen] [--harness TOOL] [--fallback [TOOL]] [--fallback-model MODEL] [--fallback-effort LEVEL] [--fallback-placement any or require-login] [--egress MODE] [--cpus N] [--memory SIZE] [--compact-at N] [--session-hours N] [--cpu-shares N] [--pids-limit N] [--no-toolchain] [--no-deps] [--agent-md PATH] [--claude-md PATH] [--skills PATHS] [--harness-config PATH] [--as NAME] [--swarm NAME] [--role ROLE] [--new] [--wait TIME] [--file PATH]... [--task -] [-- TOOL ARGS]` | gives an agent a task; it works in the background on the bus and `start` prints its name; `--no-screen` starts a bus agent in headless stream form without a screen (one-shot per start; refused beside `--terminal` or against a config fixing `mode = "terminal"`); `--bus --use ROLE` starts a library role by hand; `--session-hours 0` sets no session time limit; `--fallback TOOL` and the three after it fill the keys of the `[fallback]` table a config leaves unset, and `--as NAME --fallback` picks up an agent that stopped to move on its fallback tool; `--wait TIME`, such as `30m` or `2h`, waits up to that long for room when the host is busy, where a start otherwise refuses | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md), [host-load-protection.md](../guides/host-load-protection.md) |
| `send` | `NAME TEXT [--file PATH]... [--reply-to ROW] [--kind KIND] [--payload JSON] [--withdraw ROW] [--requires-ack] [--reply-required]`, or `--all`, `--role ROLE`, `--swarm SWARM [--role ROLE]` followed by `TEXT` | answers an agent's question or gives it more to do; `--all`, `--role` and `--swarm` send one message to every live agent they name, of kind `status` unless `--kind` says another; `--requires-ack` keeps the message open until its target replies or acknowledges it; `--reply-required` demands a reply to a work message | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md), [reliable-messages.md](../guides/reliable-messages.md) |
| `expect` | `KIND --from NAME --within SECONDS [--prefix TEXT] [--since TIME]`, `--list [--closed]`, `--withdraw ID` | registers a message you expect: one of KIND from the agent NAME, whose subject starts with `--prefix`, within SECONDS from now; the bus sends you one alert when none arrived in time; `--list` shows your open expectations, every state with `--closed`; `--withdraw` takes one back | 0, 1, 2 | [reliable-messages.md](../guides/reliable-messages.md) |
| `inbox` | `[--all] [--page N] [--priority P0 to P3] [--questions] [--clear] [--swarm NAME,NAME] [--engine ID,ID] [--no-swarm]` | lists the questions and results waiting for you, one numbered row each | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `read` | `ROW [--keep] [--swarm NAME,NAME] [--engine ID,ID] [--no-swarm]` | reads one message in full; `--keep` leaves it unread | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `questions` | `[ROW]` | lists the open questions your agents ask, or shows one whole | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `answer` | `ROW (--option N or TEXT)` | answers a question by its option number or in words | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `wait` | `[NAME] [--seconds SECONDS] [--until MODE] [--kind KINDS] [--phase PHASES] [--exclude-phase PHASES]` | waits up to 25 seconds by default for a matching message, turn completion (`--until done`), or actionable event (`--until actionable`); skipped rows stay unread; plain `wait` (and `--until message` alone) exits `0` on timeout, structured waits exit `124` | 0, 1, 2, 124 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `results` | `NAME [--to DIR]` | saves the files an agent shared as files on your computer, overwriting nothing | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `search` | `TEXT` | finds the newest messages whose subject or body has every word of TEXT | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `set` | `NAME [--model MODEL] [--effort LEVEL] [--compact-at POINT] [--harness-config PATH] [--skills PATHS] [--stop-after-turn [--for-pickup]] [--run-turns] [--switch-code KEY]` | changes a running bus agent's model, effort, compact point or tool settings file from its next turn; `--skills`, given alone, adds skills to a running agent; `--stop-after-turn` ends it after its running turn (with `--for-pickup`, keeps `/tmp` and `/var/tmp` for its next pick-up by name); `--switch-code KEY` asks it to take Dockingbird's code KEY at its next stopping point, and `-` takes the ask back; CPU and memory limits are set at start only | 0, 1, 2 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| `swarm list` | `[--json]` | lists each swarm of this home and how many agents it has | 0, 1, 2 | [swarms.md](../guides/swarms.md) |
| `swarm add` | `NAME --swarm SWARM [--role ROLE] [--send-to ROLES]` | puts an agent in a swarm and takes it out of any other; `--send-to` names the roles it may message (`a,b`), or `-` for its parent | 0, 1, 2 | [swarms.md](../guides/swarms.md) |
| `swarm remove` | `NAME` | takes an agent out of its swarm | 0, 1, 2 | [swarms.md](../guides/swarms.md) |
| `swarm role` | `NAME --role ROLE [--send-to ROLES]` | changes an agent's role in its swarm, and with `--send-to` the roles it may message | 0, 1, 2 | [swarms.md](../guides/swarms.md) |
| `swarm assign` | `NAME [--reviewer NAME] [--tester NAME] [--no-reviewer] [--no-tester]` | names the members that review and test an agent's work | 0, 1, 2 | [swarms.md](../guides/swarms.md) |
| `harbor run` | `[--harbor-commit SHA] [--keep-images] [-p DIR] [-k N] [WORDS]` | runs a Harbor benchmark task of this folder on this computer, at the Harbor commit the task repo's CI pins; each WORD it does not read goes on to `harbor run` | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor baseline` | `[--harbor-commit SHA] [--keep-images] [-p DIR] [-k N] [WORDS]` | runs the task twice, with `-a oracle`, which must score 1, then `-a nop`, which must score 0, and names both jobs | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor jobs` | none | lists the jobs that ran | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor results` | `JOB` | shows one job's results | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor clean` | `[--all] [--yes]` | removes the jobs; `--all` removes Harbor itself too; `--yes` does not ask first | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor check` | `[--harbor-commit SHA] [WORDS]` | passes each WORD to `harbor check` | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `harbor version` | `[--harbor-commit SHA]` | prints the Harbor version of that commit, or of the one the repo's CI pins | 0, 1, 2 | [harbor.md](../guides/harbor.md) |
| `repo release` | `--repository R [--json]` | drops one repository's registration: Dockingbird lists it no more, and the next start in its folder copies the branch again; R is the ID `repos.toml` records; a repository an agent still works in is refused | 0, 1, 2 | [home-layout.md](files/home-layout.md) |
| `repo forget` | `PATH` or `--missing` | drops one repository's record, or with `--missing` every record whose folder is gone, from this home's list | 0, 1, 2 | [home-layout.md](files/home-layout.md) |

Each `swarm` action changes this home's record only: no agent starts, stops or is told.
`swarm` also takes `--host NAME`, `--home NAME` and `--json`.

## Licensing and updates

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `license activate` | `[--label TEXT] [--accept-terms VERSION]` | takes one seat for this computer; the key is asked for without echo or piped in, never an argument | 0, 1, 2 | [licensing.md](../guides/licensing.md) |
| `license status` | `[--refresh]` | shows the plan, the seats and the day the term ends; `--refresh` asks the license server first | 0, 1, 2 | [licensing.md](../guides/licensing.md) |
| `license activations` | `[--release ID]` | lists the computers that hold a seat; `--release ID` frees one | 0, 1, 2 | [licensing.md](../guides/licensing.md) |
| `license deactivate` | none | gives this computer's seat back | 0, 1, 2 | [licensing.md](../guides/licensing.md) |
| `update` | `[--check] [--wait]` | gets the newest Dockingbird with Claude Code, Codex and Antigravity; with agents running, the new release takes over at once and each agent moves to it at its next stopping point, in the same container and with its conversation kept; `--wait` blocks until the roll reaches an outcome | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `update wait` | `[--to VERSION]` | waits until a rolling update in progress on this home reaches its outcome (or `--to VERSION`) | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `pin` | `TOOL VERSION`, `--clear TOOL` | runs one version of Claude Code, Codex or Antigravity, or follows the latest again (`stable` is Claude Code only); writes `versions.toml` | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `clean` | `[NAME ...] [--all] [--yes]` | frees disk; with names, deletes those stopped agents; `--all` removes everything Dockingbird made after you type `delete` | 0, 1, 2 | [clean-and-uninstall.md](../guides/clean-and-uninstall.md) |
| `completion` | `SHELL`, `--install [SHELL]` | prints the completion script for `zsh`, `bash` or `fish`, or installs it | 0, 1, 2 | [install.md](../getting-started/install.md) |

## Hosts and fleet

The scheduler's commands read your org login first; [org-file.md](files/org-file.md) holds it.

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `fleet probe` | `[--json] [--disk]` | reads this computer and its Docker; changes nothing | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet read-home` | `[--json]` | reads this home's numbers and fixed words | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet scrape` | `[--json]` | reads this home's metrics | 0, 1, 2 | [metrics.md](../guides/metrics.md) |
| `fleet hosts` | `[--json]` | lists the hosts of `hosts.toml` | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet agents` | `[--json] [--host NAME]` | lists every agent on every host | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet attach` | `[--host NAME] --container ID` | opens a remote agent's screen (or follows a no-screen container's logs, exiting cleanly when the container stops with status 0); the container id comes from `fleet agents --json` | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet hosts set` | `NAME --ssh DEST [--path PATH] [--home HOME] [--docker-host URL]`, `NAME --gcloud VM --zone ZONE --project PROJECT` | adds or updates a host in `hosts.toml` after reading it | 0, 1, 2 | [hosts.md](../guides/hosts.md) |
| `fleet hosts rename` | `OLD NEW` | renames a host in `hosts.toml` | 0, 1, 2, 69, 78 | [hosts.md](../guides/hosts.md) |
| `fleet hosts forget` | `NAME` | removes a host from `hosts.toml` | 0, 1, 2, 69, 78 | [hosts.md](../guides/hosts.md) |
| `fleet hosts add` | `NAME --os mac or linux --cores N --memory SIZE --line FIGURE=BOUND,CLEAR... [--agent-cap N] [--rank N] [--lease-headroom CORES,SIZE] [--no-swarms] [--power gcloud]` | adds a host to the pool | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet hosts policy` | `NAME [--takes-swarms yes or no] [--agent-cap N] [--rank N] [--line FIGURE=BOUND,CLEAR]... [--lease-headroom CORES,SIZE]` | changes a pool host's policy; `--lease-headroom` sets the part of its reservable share that swarms may not reserve into | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet hosts drain`, `undrain`, `remove` | `NAME` | drains a pool host so it takes no new work, undrains it, or removes it from the pool | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet describe` | `NAME or FOLDER or FILE [--project SLUG]` | prints a swarm definition's parameters and every role's settable fields as JSON, each with its type, its range or words, its default, where the default comes from and, for a parameter, the places it binds; connects to nothing | 0, 1, 2 | [swarm-parameters.md](../guides/swarm-parameters.md) |
| `fleet submit` | `NAME or FOLDER or FILE [--set KEY=VALUE]... [--values FILE] [--key KEY] [--project SLUG]` | checks a swarm definition against every rule in one pass and queues it; `--set` is repeatable and takes a parameter (`N=6`), a role's setting (`grader.count=6`) or a subagent's (`grader.helper.max=4`); `--values` reads JSON of the shape `{"params": {...}, "roles": {...}}`, and a `--set` beats it for the same key; `--key` names the swarm | 0, 1, 2, 69, 77, 78 | [swarms.md](../guides/swarms.md) |
| `fleet run` | `--cores N --memory SIZE --bound TIME [--wait TIME] [--hosts H,...] [--priority P] [--project SLUG] [--kind KIND --exclusive] -- CMD...` | leases capacity and runs a command under the lease; `--priority` is `P0` to `P3`, and a lease without it is `P2` | the command's own, 1, 2, 77, 78, 124 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet host-history` | `NAME [--since TIME]` | prints a pool host's samples, oldest first: the agents running there, the load Dockingbird did not start and each figure read; `--since` keeps those of that long back, a duration such as `30m` | 0, 1, 2, 69, 78 | [host-load-protection.md](../guides/host-load-protection.md) |
| `fleet queue` | `[--host NAME] [--metrics]` | shows each host and workload | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet why`, `ledger`, `release`, `pause`, `resume`, `cancel`, `done` | `ID` | explains why a workload waits, shows its ledger, releases it, pauses it, resumes it, cancels it, or marks it done | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet where` | `ID` | names the hosts a workload's agents are placed on, then one line per agent: its role, its step and the host and home it runs in, or `not placed` | 0, 1, 2, 69, 78 | [swarms.md](../guides/swarms.md) |
| `fleet hold` | `ID --reason TEXT` | holds a workload | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet set` | `ID --priority P0 to P3` | changes a workload's priority | 0, 1, 2, 69, 78 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet retire`, `fleet replace` | `ID NAME [--fresh] [--reason TEXT]` | retires or replaces an agent of a running swarm; `--fresh` is for replace | 0, 1, 2, 69, 78 | [swarms.md](../guides/swarms.md) |
| `fleet add` | `ID ROLE [--count N] [--reason TEXT]` | adds agents of a role to a running swarm, up to the role's `max` | 0, 1, 2, 69, 78 | [swarms.md](../guides/swarms.md) |
| `fleet assign` | `ID NAME [--reviewer R] [--tester T] [--no-reviewer] [--no-tester]` | changes who reviews and tests an agent of a running swarm | 0, 1, 2, 69, 78 | [swarms.md](../guides/swarms.md) |
| `fleet prune` | `ID --merged SHA [--reason TEXT]` | prunes a swarm's agents after their commits merged | 0, 1, 2, 69, 78 | [swarms.md](../guides/swarms.md) |
| `fleet update` | `[--release V] [--host NAME]` | moves the pool's hosts to a release, one after another, in the pool's order | 0, 1, 2, 69, 77, 78 | [updates.md](../guides/updates.md) |
| `fleet worker` | `--host NAME` | runs a host's worker, a long-running service under the machine's service manager | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `fleet admitter` | `[--metrics-port N]` | runs the admitter, a long-running service under the machine's service manager; `--metrics-port` picks the port of its metrics, 9107 by default, and 0 asks for a free one | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `cp init` | `--hub-address IPV4` | makes this home the control plane, its hub reached at IPV4 on your tailnet; refused while agents run here | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `cp token` | `--host LABEL --platform P` | adds a computer and prints the join bundle once; P is `macos` or `linux` | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `cp status` | none | lists the computers, their versions, their fleet inboxes and when each was last heard from | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `cp remove` | `LABEL` | takes a computer out at once | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `cp off` | none | makes this home a plain home again once no computer is in the fleet; refused while agents run here | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `node join` | none | joins this computer to the fleet with the bundle read from standard input, never from the command line; each agent started here from then on gets a fleet inbox beside its own; refused while agents run here | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `node leave` | none | leaves the fleet once no agent here still uses it; the agents keep running | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `org login` | `HOST[:PORT] --as KIND --role ROLE [--database NAME] [--project SLUG] [--password-stdin] [--replace]`, `--from-fleet-toml [PATH] --as KIND [--yes]` | signs this computer in to your organisation's store; KIND is `user`, `worker` or `admitter`; writes `org.toml` and `~/.pgpass` | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `org status` | none | shows the login and connects once as `user` | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `org logout` | `[--as KIND]` | takes the login away, or one kind's | 0, 1, 2 | [team-fleet.md](../guides/team-fleet.md) |
| `org create` | none | makes the store, or brings it to this release; admin only | 0, 1, 2, 69, 77, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `org projects` | `[add, set or remove SLUG] [--name TEXT] [--url URL] [--branch NAME]` | lists or changes the store's projects; admin only | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `org roles` | `[set ROLE --harness H --model M [--effort E]]`, `[unset ROLE --harness H]` | lists or changes the model and effort of each kind of role; admin only | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `org people` | `[add ROLE --account ACCOUNT]`, `[remove ROLE]` | lists or changes the store's persons; admin only | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `org members` | `[--project SLUG]`, `[add or remove ROLE --project SLUG]` | lists or changes who is a member of which project; admin only | 0, 1, 2, 69, 78 | [team-fleet.md](../guides/team-fleet.md) |
| `work status` | `[--area AREA] [--status STATUS] [--priority P] [--agent NAME] [--owner KIND] [--all]` | prints the items in work, by priority, then ETA, then id; `--agent` keeps the items that agent holds, `--owner` those of that owner kind; `--all` adds the backlog | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work show` | `ID` | prints one item's fields, then its events, newest first | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work search` | `TEXT` | prints the best 50 hits over items, events, agents, requests and answers whose words match | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work needs-you` | none | prints the items waiting on you, each with the ask it waits on | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work check` | none | prints a dependency cycle, an agent with no end on an archived item, or a request open on an archived item; exits 1 when it prints any | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work agents` | none | prints the agents that have not ended, each `working` or `past its ETA` | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work stamp` | none | prints this computer's local time as `YYYY-MM-DD HH:MM ZONE` | 0, 1, 2 | [work-queue.md](../guides/work-queue.md) |
| `work new` | `ID --title TEXT --area AREA --priority P --owner OWNER [--agent NAME] [--status STATUS] [--kind KIND] [--project SLUG] [--observed-at SHA] [--ask TEXT] [--now TEXT] [--depends-on ID,...] [--links LINK,...] [--deadline DATE]` | makes an item, in the backlog and as a feature unless `--status` or `--kind` says otherwise | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work log` | `ITEM --kind KIND --text TEXT [--pr N,...] [--agent NAME] [--stage STAGE] [--sha SHA] [--usd AMOUNT] [--ago MINUTES]` | adds one event to an item's log; KIND is `log`, `merge`, `review`, `launch` or `handback` | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work set` | `ITEM FIELD VALUE [--count N --total N --unit UNIT]` | changes one field of an item and records the change as an event | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work eta` | `ITEM --in DURATION --kind measured or estimate` | sets an item's ETA that long from now; a DURATION is `45m`, `2h`, `1h30m` or `2d` | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work agent start` | `NAME --task TEXT --kind KIND --model MODEL --effort EFFORT [--item ID] [--pr N] [--workload ID] [--eta DURATION]` | records an agent that has started | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work agent eta` | `NAME --eta DURATION [--why TEXT]` | moves a running agent's ETA, keeping the reason | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work agent done` | `NAME --outcome OUTCOME [--result TEXT]` | records an agent's end; OUTCOME is `done`, `partial`, `blocked` or `stopped` | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work requests` | `[--all]` | prints the open requests; `--all` adds the answered ones | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work request show` | `N` | prints one request with its body and each answer | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work request new` | `--from NAME --kind KIND --title TEXT [--to NAME] [--item ID] [--priority P] [--observed-at SHA] (--text TEXT or --file PATH)` | files a request and prints its number | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work request info` | `N --text TEXT` | adds the requester's own word to a request that waits for more information | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `work respond` | `N --decision DECISION [--item ID] (--text TEXT or --file PATH)` | answers a request | 0, 1, 2, 69, 78 | [work-queue.md](../guides/work-queue.md) |
| `inspect swarm` | `[--swarm NAME] [--roster] [--host NAME] [--home NAME] [--json]` | reads this home's agents and, for every pair, whether one may message the other; reads only, and it reads homes of other versions | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `inspect capabilities` | `[--host NAME] [--home NAME] [--json]` | says what this Dockingbird can answer; reads only | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `inspect instances` | `[--host NAME] [--home NAME] [--json]` | lists the Dockingbird homes on this computer, as `homes` does; reads only | 0, 1, 2 | [updates.md](../guides/updates.md) |
| `inspect config` | `[--agent NAME] [--host NAME] [--home NAME] [--json]` | shows this home's settings, or with `--agent` the settings that agent runs with: its model and effort, its limits, its tool versions and the names of its environment variables; a value that is not a tool's is never shown; reads only | 0, 1, 2 | [updates.md](../guides/updates.md) |

Every `work` action takes `--json`, which prints one JSON line for each line it prints, and `--as KIND` to connect as `user`, `worker` or `admitter`.
`fleet` takes `--as KIND` too.

## Connections and configs

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `connect` (GitHub) | `NAME --github OWNER/REPO [--key PATH or --agent] [--branch BRANCH] [--known-hosts PATH] [--push-to PATTERN]... [--pulls --base PATTERN [--merge-into PATTERN] [--merge-method METHOD]]` | lets agents fetch and push a GitHub repo, push to allowed branch patterns, and open, comment on or merge pull requests without seeing your SSH key or GitHub token | 0, 1, 2 | [github.md](../guides/github.md), [connections.md](../guides/connections.md) |
| `connect` (folder) | `NAME --folder PATH` | gives agents a folder of this computer, read-only unless its config says `write` | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (database) | `NAME --database URL [--password] [--writes]` | gives agents a read-only database, or writes through the broker with `--writes`; they never see its password | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (service) | `NAME --service FILE` | registers a program of this computer and its typed arguments, run by `serve` | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (MCP) | `NAME --mcp URL` | registers a streamable-HTTP MCP server for the swarm roles that list `NAME` | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (browser) | `NAME --browser BROWSER` | lends your `chrome`, `firefox` or `safari` while `serve` runs | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (vault) | `NAME --vault gopass [--store NAME] --login ALIAS ORIGIN USERNAME... [--identifier-first ALIAS...] [--totp ALIAS...]` | connects a gopass store whose logins `serve` types into the agent's browser; `--identifier-first ALIAS` marks a login whose page asks for the username first and the password on a second step | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connect` (grants) | `[NAME] --config FILE [--to AGENT --until ISO]`, `NAME --to-role ROLE --until ISO`, `NAME --revoke --role ROLE [--swarm KEY]` | grants a connection to an agent or a swarm role until a time, or revokes a role's grant | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `connections` | `[NAME] [--release]` | lists connections and who may use them; `--release` frees a push whose result is unknown | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `revoke` | `NAME --to AGENT` | takes a connection from one agent | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `disconnect` | `NAME` | disables a connection and removes Dockingbird's copy of its key | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `serve` | `NAME [--once]`, `--all [--once]`, `--unit` | runs a service, browser or vault connection here as you; `--unit` prints the launchd or systemd unit that runs `serve --all` at login | 0, 1, 2 | [connections.md](../guides/connections.md) |
| `watch` | `NAME [--no-open]` | shows an agent's or standalone browser in your VNC viewer and lets you take over its screen | 0, 1, 2 | [agent-browser.md](../guides/agent-browser.md), [standalone-browser.md](../guides/standalone-browser.md) |
| `browser start` | `[--as NAME] [--egress MODE] [--allow ENTRY]...` | starts a persistent standalone containerized Chrome sidecar for external host agents or operators | 0, 1, 2 | [standalone-browser.md](../guides/standalone-browser.md) |
| `browser stop` | `[NAME ...] [--all]` | stops and removes one or more standalone browsers along with their volumes, proxies, screenshots and records | 0, 1, 2 | [standalone-browser.md](../guides/standalone-browser.md) |
| `browser list` | none | lists standalone browsers with running state, lifecycle (`persistent` or `ephemeral`), egress mode and creation time | 0, 1, 2 | [standalone-browser.md](../guides/standalone-browser.md) |
| `browser watch` | `NAME [--no-open]` | opens the live VNC viewer to watch or take over a standalone browser's screen | 0, 1, 2 | [standalone-browser.md](../guides/standalone-browser.md) |
| `browser mcp` | `[--as NAME] [--egress MODE] [--allow ENTRY]...` | runs a stdio MCP server exposing the 11 Chrome `browser_*` tools directly to an external host agent without an agent container (attaches to a running persistent `--as NAME`, or lazily starts an ephemeral sidecar and tears it down on `browser_release` or stdio EOF) | 0, 1, 2 | [standalone-browser.md](../guides/standalone-browser.md) |
| `config add` | `PATH [--name NAME]` | copies a config into Dockingbird so its commands work in every repo | 0, 1, 2 | [your-own-commands.md](../guides/your-own-commands.md) |
| `config list` | none | lists each config, this repo's first, and each one that cannot run | 0, 1, 2 | [your-own-commands.md](../guides/your-own-commands.md) |
| `config remove` | `NAME` | removes an added config's copy | 0, 1, 2 | [your-own-commands.md](../guides/your-own-commands.md) |
| your own command | `["TASK"]` and the options of `start` but `--command` | a command a config adds, such as `dockingbird review "task"`, which is `start --command review`; Dockingbird ships none | 0, 1, 2 | [your-own-commands.md](../guides/your-own-commands.md) |

## MCP and GUI

| Command | Arguments | What it does | Exit | Guide |
|---|---|---|---|---|
| `mcp install` | `[--show] [--connected NAME] [--check]` | connects Dockingbird's tools to each Claude Code, Codex and Antigravity (`agy`) on your path and prints how to undo it | 0, 1, 2 | [mcp-server.md](../guides/mcp-server.md) |
| `mcp` | none | the stdio server your harness starts; you never run it yourself; tools in [mcp.md](integration/mcp.md) | 0, 1, 2 | [mcp-server.md](../guides/mcp-server.md) |
| `ui` | none | opens the Dockingbird GUI, `dockingbird-gui`, in this terminal over your inbox and every agent, one tab for each terminal agent; `ctrl+b q` leaves it with the agents working, and `ui` opens it again as it was; it needs a terminal and refuses a pipe or a script | 0, 1, 2 | [gui.md](../guides/gui.md) |
| `ui stop` | none | stops the GUI's one server, which ends every attached view; needs no terminal | 0, 1, 2 | [gui.md](../guides/gui.md) |
| `ui --install` | none | gets the `dockingbird-gui` this Dockingbird pins and installs it in Dockingbird's folder; needs no terminal | 0, 1, 2 | [gui.md](../guides/gui.md) |
| `native` | `SUBCOMMAND [ARGS]` | runs the low-level host coordination engine without Docker (advisory isolation, for development and tests; `dockingbird native -h` lists its actions) | 0, 2–7 | [operator-guide.md](../operator-guide.md) |

`ui` runs the GUI that `ui --install` put in Dockingbird's folder, else a `dockingbird-gui` on your PATH, and only the version this Dockingbird pins; `DOCKINGBIRD_GUI` names another file to run, for development.
