---
title: Limits
summary: The bounds on sessions, agents per home, files, names, repositories, connections, licenses and fleet calls that the Dockingbird guide states, one row each with its figure.
audience: daily
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Limits

This page lists the bounds the Dockingbird guide gives a figure for, one row for each bound.
A row holds the figure, what it limits and the page that explains it.
Where a config or a flag changes a bound, the row says which one, and a bound without a figure in the guide has no row.

## Agents and sessions

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Session of a bus agent | 12 hours by default; `0` (no time limit) or 1 to 168 (up to 8760 for a swarm role) | how long an agent runs before it ends itself; set with `--session-hours` or `[limits] session_hours`, or a role's `session_hours` | [app-config.md](files/app-config.md) |
| Turn deadline | none | a turn runs until it ends, unless a config sets `[limits] turn_minutes` (at least 1) | [app-config.md](files/app-config.md) |
| Idle stop | 30 minutes | Dockingbird turns itself off after this long with no agent; the next command turns it back on | [daily-loop.md](../guides/daily-loop.md) |
| Agent numbers | 9999 per tool or command | past it a start without `--as` starts nothing and exits 1 | [delegating-tasks.md](../guides/delegating-tasks.md) |
| Agents per home | 48 | the running agents one home holds, the default home included; the next start refuses with `HOST_AGENT_CAP`, and more agents on one computer need a second home | [host-load-protection.md](../guides/host-load-protection.md) |
| Host reading for the start guard | 180 seconds | on a host of the pool, a start is refused with the stale form of `HOST_OVERLOADED` while the worker's `guard.json` is older than this or does not parse; the worker writes it every 30 seconds | [host-load-protection.md](../guides/host-load-protection.md#3-read-the-hosts-load) |
| `start --wait` | 1 second to one day | a whole number with `s`, `m` or `h`, such as `30m`; a start waits this long for room, and a value without a unit is refused with `START_WAIT_INVALID` | [host-load-protection.md](../guides/host-load-protection.md#2-wait-for-room) |
| Container limits | none unless set | `--cpus`, `--memory` and `[limits] cpus` and `memory` set them | [commands.md](commands.md) |
| Sign-in retries | 3 | a Claude turn that Anthropic refused for its sign-in is tried again after 30, 60 and 120 seconds | [sign-in-and-api-keys.md](../guides/sign-in-and-api-keys.md) |
| Rule retries in a row | 3 by default, 1 to 100 | the retries of one delivery under a `[fallback]` rule; set with `retry_max` | [app-config.md](files/app-config.md#keys-of-fallback) |
| Wait before a rule retry | 5 minutes by default, 1 second to 24 hours | set with `[fallback]` `retry_wait` | [app-config.md](files/app-config.md#keys-of-fallback) |
| Usage-limit retries | after 1, 5 and 15 minutes, then every 30 minutes, until 24 hours after the first failure | a `usage_limit` failure under a `[fallback]` rule; `retry_wait` and `retry_max` do not apply | [app-config.md](files/app-config.md#keys-of-fallback) |
| Moves to the fallback tool | 1 per agent by default | an agent never moves back and forth between its tools | [your-own-commands.md](../guides/your-own-commands.md#a-fallback-tool) |
| Fallback pick-ups | 3 per agent | the pick-ups the fallback watcher on this computer runs for an agent before `status` names the command | [your-own-commands.md](../guides/your-own-commands.md#a-fallback-tool) |
| `fleet probe` | 20 seconds per read, 60 seconds in all | a read of this Mac and its Docker | [hosts.md](../guides/hosts.md) |

## Messages and retention

Every setting here is a `DOCKINGBIRD_` variable. [environment-variables.md](environment-variables.md#message-settings) gives its full name and says how a change reaches Dockingbird, and a value outside its bounds stops the command before it runs.

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Message bodies | 90 days by default, 1 to 365 | a body is marked expired after this long, a read of it is then refused with `CONTENT_EXPIRED`, and the next retention pass deletes it; the envelope stays; `MESSAGE_BODY_RETENTION_DAYS` | [message-persistence.md](../concepts/message-persistence.md#retention) |
| Events | 30 days by default, 1 to 3,650 | the bus's replay history; `EVENT_RETENTION_DAYS` | [message-persistence.md](../concepts/message-persistence.md#retention) |
| Request receipts | 90 days by default, 3 to 3,650 | the records that make a retried send return its first result; `REQUEST_RECEIPT_RETENTION_DAYS` | [message-persistence.md](../concepts/message-persistence.md#retention) |
| Rows deleted per table in one pass | 10,000 by default, 1 to 1,000,000 | a retention pass runs at the start of a host command, at most once an hour, so a large backlog takes several passes; `RETENTION_PRUNE_BATCH_ROWS` | [message-persistence.md](../concepts/message-persistence.md#retention) |
| Pending delivery expiry | 7 days by default, 1 to 90 | a delivery that stays `pending` this long expires, accepted work never does; `MESSAGE_EXPIRY_DEFAULT_DAYS` | [message-persistence.md](../concepts/message-persistence.md#limits-on-pending-work) |
| Pending deliveries of one session | 200 by default, 10 to 10,000 | with this many waiting, the next send to that session is refused with `PROJECT_BUSY` and the reason `BACKPRESSURE`; `PENDING_DELIVERIES_MAX` | [message-persistence.md](../concepts/message-persistence.md#limits-on-pending-work) |
| Time between reminders of one message | 300 seconds by default, 60 to 3,600 | how long a pending delivery waits before the target sees it again; `SURFACE_REMINDER_INTERVAL_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Reminders per message | 2 by default, 0 to 5 | the times a delivery is shown again; `STOP_REMINDERS_MAX` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Reply deadline of a P0 message | 120 seconds by default, 10 to 3,600 | the time after the send when the sender gets one `reply overdue:` alert for a marked message; `P0_ACCEPTANCE_DEADLINE_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Reply deadline of a P1 message | 900 seconds by default, 60 to 86,400 | the same for P1; `P1_ACCEPTANCE_DEADLINE_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Reply deadline of a P2 message | 14,400 seconds by default, 300 to 604,800 | the same for P2; `P2_ACCEPTANCE_DEADLINE_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Reply deadline of a P3 message | 86,400 seconds by default, 3,600 to 604,800 | the same for P3; `P3_ACCEPTANCE_DEADLINE_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Wait before a `target ended:` alert | 300 seconds, fixed | how long after an agent session's end the sender of a message it left open is alerted; `TARGET_ENDED_GRACE_S` | [reliable-messages.md](../guides/reliable-messages.md#2-what-happens-while-it-is-open) |
| Recipients of one send | none by default (0), any whole number from 0 | a positive value refuses a send whole when it lists, or a group expands to, more recipients; `RECIPIENTS_MAX` | [reliable-messages.md](../guides/reliable-messages.md) |

P0 must stay below P1, and P1 below P2.

## Files and sizes

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Rules text of one agent | 64 KB | Dockingbird's rules plus the project's rules file; a longer text stops the start | [trust-and-repo-settings.md](../guides/trust-and-repo-settings.md) |
| `--agent-md` and `--claude-md` file | 1 MB | a regular UTF-8 text file with no Dockingbird credential in it, else nothing starts | [commands.md](commands.md) |
| Entries of one `skills.path` or `--skills` | 16 | the skill folders or skills folders one config's `[skills]` or one `--skills` names | [skills.md](../guides/skills.md) |
| Skills of one agent | 32 | a config's and a start's together | [skills.md](../guides/skills.md) |
| Files of one skill | 64 | the files under one skill folder | [skills.md](../guides/skills.md) |
| Depth of a skill's file | 8 path parts | how deep a file may sit under its skill folder | [skills.md](../guides/skills.md) |
| One skill file | 1 MiB | one file of a skill | [skills.md](../guides/skills.md) |
| One agent's skills | 16 MiB | all its skills together, as Dockingbird records them (`CONFIG_SKILLS_MAX_BYTES`) | [skills.md](../guides/skills.md) |
| Registered session configs | 1,028 | registered configs per installation (`CONFIGS_MAX`), with least-recently-used eviction of inactive copies while live and selected configs stay protected; checkout configs under `.dockingbird/` are read without cap | [your-own-commands.md](../guides/your-own-commands.md) |
| Codex's skills listing | 10,000 tokens | the `skills.max_context_tokens` Dockingbird sets for a Codex agent with skills | [skills.md](../guides/skills.md) |
| `hosts.toml` | 1 MiB | a regular file of yours; a larger one is refused | [hosts-file.md](files/hosts-file.md) |
| Host name | 56 characters | lowercase letters, digits and dashes, one per file, never `local` | [hosts-file.md](files/hosts-file.md) |
| Service program output | 64 MiB and 10,000 entries | what a program you connected as a service may write to its output folder | [connections.md](../guides/connections.md) |
| First image build | about 1 GB, about 5 minutes | the download of the first `dockingbird claude`, once | [first-run.md](../getting-started/first-run.md) |
| Ubuntu package pool | 441 MB | the folder the first build fills, once per snapshot | [first-run.md](../getting-started/first-run.md) |

## Repositories and connections

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Repositories per project | no limit | a project registers any number of repositories, one for each folder whose branch a start copies; the cap of 100 is gone, and `dockingbird repo release --repository R` drops one registration | [daily-loop.md](../guides/daily-loop.md#drop-a-repository-registration) |
| Enabled connections | 500 | `dockingbird connect` of a new name at this many enabled is refused with `CONNECTION_TOO_MANY`; a name already enabled is not counted, and `dockingbird disconnect NAME` frees a place | [connections.md](../guides/connections.md) |

## Swarm definitions

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Definition file | 64 KiB | one `swarm.toml` | [swarm-definition.md](files/swarm-definition.md) |
| Brief or instructions file | 1 MiB | one text a role names | [swarm-definition.md](files/swarm-definition.md) |
| Parameters | 32 | the entries of one definition's `[params]` | [swarm-definition.md](files/swarm-definition.md#parameters) |
| Parameter name | 32 characters | letters, digits and `-` | [swarm-definition.md](files/swarm-definition.md#parameters) |
| `text` parameter value | 120 characters, or the parameter's `max_chars` | one printable line | [swarm-definition.md](files/swarm-definition.md#parameters) |
| Agents of a swarm at its start | 48 | the roles' counts together, and each role's `count` and `max` | [swarm-definition.md](files/swarm-definition.md#role-keys) |
| Helpers at once | 20 | a role's subagent `max` | [roles-and-connections.md](files/roles-and-connections.md#subagent-block) |

## License

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Computers per seat | 3 | one seat is one person with up to three computers; a second home on one computer shares its computer | [licensing.md](../guides/licensing.md) |
| Activations list | 80 computers | `license activations` shows the 80 seen longest ago and says how many more there are | [licensing.md](../guides/licensing.md) |
| Unreleased computer | 90 days | a computer never released stops counting by itself after this long | [licensing.md](../guides/licensing.md) |
| Check-in | once a day | a start whose last check-in is older checks in first; a failed check-in never stops the start | [licensing.md](../guides/licensing.md) |

## Fleet and control plane

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| Computer label | 8 characters | lowercase letters and digits, starting with a letter, in `cp token --host LABEL` | [team-fleet.md](../guides/team-fleet.md) |
| Agent name on a joined home | 63 characters less the label and its dash | a longer name is refused with `FLEET_NAME_TOO_LONG` | [team-fleet.md](../guides/team-fleet.md) |
| Control plane overview | 100 fleet sessions | `status` on the control plane and `cp status` list this many and say `truncated` past it | [team-fleet.md](../guides/team-fleet.md) |
| Join bundle | 4096 bytes | what `node join` decodes | [team-fleet.md](../guides/team-fleet.md) |
| Fleet call | 30 seconds | how long a call waits for its answer | [team-fleet.md](../guides/team-fleet.md) |
| Agent's fleet inbox | 10 seconds | a read or heartbeat from an agent's own fleet inbox | [team-fleet.md](../guides/team-fleet.md) |
| Silent control plane | 40 seconds | a member finds a silent control plane within this time, then reconnects by itself | [team-fleet.md](../guides/team-fleet.md) |
| Messages waiting for one fleet agent | 200 | messages to a fleet agent whose home is asleep, held on the control plane's store | [team-fleet.md](../guides/team-fleet.md) |
| Hub connections | 1024 | one for each member and one for the control plane | [team-fleet.md](../guides/team-fleet.md) |
| Store connection | 5 seconds | how long each fleet scheduler command waits for the database; then it ends 69 | [exit-codes.md](integration/exit-codes.md) |
| Agent cap of a pool host | 48 by default, at most 48 | `fleet hosts add` and `fleet hosts policy` take `--agent-cap N` up to the cap of a home | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Host sample size | 16,384 bytes | the size of one host's running-agents sample in the fleet store | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Lease headroom | none unless set | `--lease-headroom CORES,SIZE` on `fleet hosts add` or `fleet hosts policy` is the part of the host's reservable share that swarms may not reserve into; a value above the share is refused | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Lease priority | P2 by default | `fleet run --priority P` records the lease with that priority, P0 to P3, the words of `fleet set` | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Pending lease read | every 5 seconds | how often `fleet run` reads its lease while it waits for a host, so a short check starts within seconds of its admission | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Forced stop | 10 minutes | an idle agent that the fleet asked to stop or retire and that has not stopped by then is stopped by name, once; an agent with a turn running is never stopped this way | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Fleet event record | 4096 bytes | a record over it leaves members out in a fixed order, and `fleet why` says how many hosts it left out | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| Host history | 30 days | the samples `fleet host-history` prints | [host-load-protection.md](../guides/host-load-protection.md#3-read-the-hosts-load) |
| `fleet run` wait | 30 minutes by default | `--wait`; a lease not taken by then is given up and the command ends 1 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet run` bound | at most one day | `--bound`; at the bound the command is interrupted and `fleet run` ends 124 | [fleet-scheduler.md](../guides/fleet-scheduler.md) |
| `fleet read-home` | 200 agents and rows, 30 seconds per home | the rest is counted | [hosts.md](../guides/hosts.md) |
| ssh to a host | 15 seconds | a host that does not answer in this time is not reached | [hosts.md](../guides/hosts.md) |

## Tools and tool calls

| Bound | Figure | What it limits | Explained in |
|---|---|---|---|
| First tool download | 15 minutes | how long a start waits for a first download of Claude Code, Codex or Antigravity, or for a version you pinned | [updates.md](../guides/updates.md) |
| `agent_wait` | 1 to 45 seconds | the `timeout_s` of the MCP tool | [mcp.md](integration/mcp.md) |
| Docker waking | 2 minutes | how long a command waits for Docker to answer after a sleep, then it says Docker is answering slowly | [daily-loop.md](../guides/daily-loop.md) |
