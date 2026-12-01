---
title: Dockingbird changes from v0.15.29 to v0.15.64
summary: One page of the customer-facing changes in each release from v0.15.29 to v0.15.64, newest first, with the upgrade step of each release that needs one.
audience: daily
commands:
  - dockingbird antigravity
  - dockingbird login antigravity
  - dockingbird start --no-screen
  - dockingbird update
  - dockingbird update --wait
  - dockingbird stop --for-pickup
  - dockingbird start --bus --use
  - dockingbird connect --github
  - dockingbird repo forget
  - dockingbird fleet update
  - dockingbird fleet submit
  - dockingbird fleet assign
  - dockingbird fleet attach
  - dockingbird fleet hosts policy
  - dockingbird org create
  - dockingbird ui --install
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Dockingbird changes from v0.15.29 to v0.15.64

This page lists the customer-facing changes across releases v0.15.29 through v0.15.64, newest first: new commands and flags, changed defaults, GUI updates and the upgrade step when a release needs one. Earlier releases are on [v0.7.0 to v0.15.28](changes-v0.7.0-to-v0.15.28.md) and [v0.6.5](v0.6.5.md); [the next release's draft](next.md) holds unreleased changes. [Updates](../guides/updates.md) explains `dockingbird update`, and [Commands](../reference/commands.md) lists every argument.

Read these two notes before you jump across several releases:

- **Kernel migrations cannot be undone:** v0.15.37 (`0035_session_renewal`), v0.15.40 (`0036_deliveries_successor`), v0.15.41 (`0037_github_operations`) and `0038_antigravity_harness`. A home that applies a migration cannot run an older coordinator image (`SCHEMA_AHEAD`).
- **Fleet-store migrations need `dockingbird org create` first:** run `dockingbird org create` as the fleet schema owner before restarting workers and the admitter on v0.15.33 (`0015_ledger_refused`, `0016_pinned_pairs`), v0.15.42 (`0017_host_sample_bytes`, `0018_agent_names_key_first`), v0.15.47 (`0019_held_outcome`) and `0020_antigravity_harness`. Older workers keep running beside it until restarted.

## v0.15.64

- **Codex resume stability and browser sidecar hand-on:** fixes Codex bus agents exiting on `dialog_again` after a resume (writing `[features] hooks = false` and `[tui] resume_cwd = "current"` into managed Codex config on Codex 0.171.0+ screen-mode bus sessions, and holding deliveries in `screen_held` if a modal blocks) and preserves established browser sidecars and egress proxies across unasked exits and `--for-pickup` continuations for up to 72 hours (`agents/<name>/browser.json`).
- **1,028 registered session configs with LRU eviction:** raises the registered session-config cap (`CONFIGS_MAX`) from `32` to `1,028` and evicts inactive copies in least-recently-used order so high-volume launches no longer fail with `TOO_MANY`, while live and selected configs stay protected.
- **macOS net swap growth gate:** changes the macOS fleet swap admission gate to evaluate five-minute net swap growth (`swap_growth_pages_per_min`, swap-outs minus swap-ins floored at zero) instead of gross swap-outs, stopping routine compressor flushes from holding healthy Macs red while preserving existing host bounds across rolling updates.

## v0.15.63

- **Explicit `--no-screen` flag on `start` and config commands:** adds `--no-screen` to start a bus agent in headless stream form without a screen, and removes the implicit argument-sniffing screen drop (`START_STREAM_FORM`). Owner arguments after `--` (such as `--disallowedTools` and `--strict-mcp-config`) and a config's `harness_args` now keep the screen form unless `--no-screen` is passed; `--no-screen` is one-shot per start and is refused beside `--terminal` or against a config fixing `mode = "terminal"`.
- **Antigravity compact point (`--compact-at`):** enables `--compact-at` and role `compact_at` (`100K` to `1M` tokens, or `auto`) for Antigravity agents, passed to `agy` as `AGY_CLI_AUTO_COMPACT_OVERRIDE` on start and on `dockingbird set NAME --compact-at`.

## v0.15.62

- **Clean `fleet attach` exit for no-screen containers:** `dockingbird fleet attach` for no-screen containers now exits cleanly on its own when the followed container stops and `docker logs --follow` ends with status 0, closing its GUI tab automatically instead of blocking on input; non-zero log disconnects still stay open with `FLEET_FOLLOW_FAILED`.
- **GUI `0.1.26`:** pins `dockingbird-gui` `0.1.26`. Finished container and agent-screen tabs now close automatically on clean fleet and status polls even when an attached log view, older CLI, remote attach, or held screen does not exit on its own, while fresh failed starts stay held until Enter and worktree parent workspaces are preserved.

## v0.15.61

- **Licensing (`zeusfyi-license 0.1.4`):** pins `zeusfyi-license` `0.1.4` (macOS and Linux arm64 binaries and notices), embedding both the active `2026-10` production signing key and the offline standby `2026-11` key.
- **GUI `0.1.25`:** pins `dockingbird-gui` `0.1.25`. An agent's tab is now the agent's own screen rather than a shell with the attach typed into it, so the tab closes when the agent ends or you detach, a cold restart no longer brings agent tabs back as idle shells, and a lost binding no longer opens a duplicate tab. A screen that fails within 10 seconds keeps its message on screen until Enter.
- **Antigravity macOS Keychain login watch:** `dockingbird login antigravity --here` now reads and watches Antigravity OAuth tokens stored in the macOS Keychain (`go-keyring`) in addition to the token file.
- **Explicit `--base-url` login gateways in proxy egress modes:** preserves explicit `--base-url` login gateways for both Claude and Codex in `models` and `allowlist` proxy egress modes.
- **Shipped roles streamlined:** retires the `hands` library role and `dockingbird-hands` agent definition; Dockingbird ships five roles (`coordinator`, `implementer`, `reviewer`, `tester`, and `reader`).
- **Screen-mode error telemetry:** classifies safety refusals (`error_class`) and captures in-turn tool error telemetry in screen (`tty`) mode.

## v0.15.60

- **GUI `0.1.24` (silent by default):** Pins `dockingbird-gui` `0.1.24`, which removes the built-in notification sound files so notification audio stays silent unless you configure custom audio paths.
- **Public documentation and issue links:** `dockingbird --help` and bug-report messages now point directly to this public repository (`github.com/zeus-fyi/dockingbird-sdk` and its `/issues`).

## v0.15.59

- **Package-index `update` & `ui --install`:** On a package-index install, `dockingbird update` and `dockingbird ui --install` skip the desktop GUI download cleanly (printing `GUI_INDEX_UNAVAILABLE` and exiting `0`) until the release index distributes the desktop GUI.
- **Pinned license client notices:** Verifies the SHA-256 of `zeusfyi-license` `0.1.3` notices and installs `NOTICES.txt` beside the binary under `bin/zeusfyi-license.legal/`.
- **GUI `0.1.23`:** Pins `dockingbird-gui` `0.1.23` with updated Rust dependencies and `tokio::signal` handling on Unix.

## v0.15.58

- **Antigravity host-login refresh fix:** `dockingbird start` no longer refuses a followed Antigravity host login (`dockingbird login antigravity --here`) with `START_LOGIN_HERE_EXPIRED` when the host file's short-lived `access_token` expires, because Antigravity refreshes itself inside the container using its refresh token. Removed host logins still refuse with `START_LOGIN_HERE_GONE`.

## v0.15.57

- **Antigravity (`agy`) harness is now GA:** `dockingbird antigravity` is promoted to general availability alongside Claude Code and Codex, with container OAuth login (`dockingbird login antigravity`), Gemini API key (`dockingbird login antigravity --api-key`), and Google Cloud ADC (`dockingbird login antigravity --adc -`).
- **GUI `0.1.22`:** Pins `dockingbird-gui` `0.1.22` with full GUI start, terminal reattach, and agent-pane parity for Antigravity.

## v0.15.56

- Pins `dockingbird-gui` `0.1.21` (with its verified `LICENSE`, `NOTICE` and `THIRD-PARTY-NOTICES.txt` bundle installed beside the binary).

## v0.15.54

- **Codex default service tier:** every Codex session Dockingbird starts writes `service_tier = "default"` into `CODEX_HOME/config.toml` so sessions run on standard pricing instead of priority/fast tier. Override per session or role in a `harness_config` file or with `-c service_tier=...`.

## v0.15.53

- **Scoped peer notices:** join, leave and starting-roster peer notices now group agents by their swarm first, then by repository for non-swarm agents. Standalone scratch agents started outside a swarm no longer emit or receive join/leave notices across unrelated sessions.

## v0.15.52

- **Swarm role `folders` and longer sessions:** a `[[role]]` or library role may now declare `folders` mapping connected folder names (listed in `connections`) to `"read"` or `"write"`, mounting marked folders read-write in its agents. A role's `session_hours` now accepts up to `8760` hours (held to the host home's `DOCKINGBIRD_CONFIG_SESSION_HOURS_MAX` ceiling at start).

## v0.15.51

- Removes the experimental external computer-use route, input channel and coding arena modules from Dockingbird. The container browser path (`browser_*` tools and `dockingbird watch`) is unchanged.

## v0.15.50

- **Bounded stop-after-turn holds (`STOP_HELD`):** an agent asked to stop after its turn (pause, cancel, `fleet done`, retire, or `set NAME --stop-after-turn`) no longer waits out its session time limit behind unsent text in its screen. After 5 minutes the hold logs `STOP_HELD`, untouched input is cleared after another 5 minutes, and the fleet engine stops an idle non-moving agent by name after 30 minutes (`FLEET_STOP_HELD_S`).

## v0.15.49

- **`dockingbird stop NAME --for-pickup`:** stops an agent while keeping its `/tmp` and `/var/tmp` files for its next pick-up by name. Status and `set` advice that tells you to stop and pick up an agent now includes `--for-pickup`. Without `--for-pickup`, a stop removes the pair as before.
- **Hub relay queuing:** when a member exceeds 4 concurrent fleet calls at the hub relay, requests wait in arrival order up to 2 seconds (up to 12 queued per member) instead of refusing immediately.

## v0.15.48

- **Expanded third-party notices:** third-party notices now include the components of the pinned license client and GUI binaries.
- **Fleet link recovery:** member fleet links and the hub relay log why a connection dropped and reconnect cleanly.

## v0.15.47

- **GUI and license client legal files:** `dockingbird ui --install` and `dockingbird update` verify and install the GUI's five pinned legal files (`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.txt`, `dockingbird-gui-licences.json` and `SHA256SUMS`) into `bin/dockingbird-gui.legal/`. When the release pins `zeusfyi-license` notices, they are verified and written into `bin/zeusfyi-license.legal/NOTICES.txt`.
- **Auto-resume for held swarms:** a swarm held for `no_agents` resumes automatically once its home lists one of its agents again. Review `dockingbird fleet queue` and run `dockingbird fleet done ID` for any old held swarms you no longer want before upgrading.
- **Upgrade step:** run `dockingbird org create` for fleet migration `0019_held_outcome` before restarting workers and the admitter.

## v0.15.46

- **Preserved `/tmp` on unasked ends:** an agent picked up by name after an end nobody asked for (such as a container crash or host reboot) keeps its `/tmp` and `/var/tmp` data.

## v0.15.45

- **Exact release pins and package notices:** installs resolve exact dependency versions checked for each release, and the installed wheel ships with `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- `work agent done` now accepts engine-added agents.

## v0.15.44

- **Rolling updates preserve `/tmp`, `/var/tmp` and raised limits:** agents moving to a new container during an engine rolling update keep their `/tmp`, `/var/tmp` and any raised container resource limits.
- The admitter skips a single malformed workload instead of stalling admission of the rest of the queue.

## v0.15.43

- Messages wait while a question is open in an agent's screen instead of interrupting the prompt.

## v0.15.42

- **48 agents per home:** `HOME_AGENT_CAP`, swarm role counts and `fleet hosts add --agent-cap` default/max increase from `24` to `48`, and host samples grow to `16,384` bytes. Raise existing hosts with `dockingbird fleet hosts policy NAME --agent-cap 48`.
- **Swarm-first agent names:** new engine swarms name agents `<key>-<role>-<n>-<7 hex>` (instead of `w<7 hex>-<role>-<n>`).
- The image's Python removes the unused Berkeley DB `_dbm` module.
- **Upgrade step:** run `dockingbird org create` for fleet migrations `0017_host_sample_bytes` and `0018_agent_names_key_first` before restarting workers.

## v0.15.41

- **GitHub branch pushes and pull request actions:** `dockingbird connect NAME --github OWNER/REPO` adds `--push-to PATTERN`, `--pulls --base PATTERN`, `--merge-into PATTERN` and `--merge-method METHOD`. Agents push to allowed branch patterns via `git.push` (never forced) and open, comment on or merge pull requests (`github.pr.create`, `github.pr.comment`, `github.pr.merge`) while the GitHub token stays with Dockingbird. See [Connect agents to GitHub](../guides/github.md).
- Applies kernel migration `0037_github_operations`.

## v0.15.40

- **Faster session takeover on busy homes:** kernel migration `0036_deliveries_successor` adds an index so opening or resuming sessions no longer times out with `PROJECT_BUSY` on homes with many deliveries.
- `dockingbird fleet update --release` no longer marks a Mac home that updated the GUI as failed.
- `dockingbird fleet submit` reads role `skills` paths from the checkout's `HEAD` commit rather than the dirty working tree.

## v0.15.39

- **Marked messages and reliable replies:** marked `status`, `decision`, `review_result` and `alert` deliveries state on arrival that they require acknowledgment or reply; `bus_ack accepted` reports `next_step`; `bus_context` reports each delivery's real `reply_required`; operator MCP `agent_send` accepts `reply_required` and `requires_ack`; and senders receive a `target ended:` alert when a target agent ends with an open task, question, handoff or review request (`TARGET_ENDED_GRACE_S`, 300 seconds).
- `dockingbird fleet update --release` resolves annotated release tags to their target commit.

## v0.15.38

- Hardens `dockingbird serve` against transient database or coordinator restarts, prevents duplicate `serve` processes on one connection, and retries delivery of completed browser sign-in results.

## v0.15.37

- **`session_hours = 0` (no time limit):** bus agents started with `--session-hours 0` or `[limits] session_hours = 0` run without a session expiry deadline (applies kernel migration `0035_session_renewal`).
- `config list` names the tool of an agent's own fallback, and `serve` no longer waits 30 minutes on an undelivered result.

## v0.15.36

- **`dockingbird update --wait`:** blocks until a rolling update reaches an outcome; a stopped Dockingbird also picks up the new release automatically at its next command.
- **`dockingbird start --bus --use ROLE`:** starts a library role by hand on the bus.
- `dockingbird fleet update` reports a clear per-host outcome, and moved agents preserve their fleet inbox.

## v0.15.33 to v0.15.35

- `dockingbird status` refuses clearly when Docker is not running.
- `dockingbird fleet why` reports engine-refused ledger lines (`0015_ledger_refused`), and `dockingbird fleet assign` pins reviewer/tester pairings (`0016_pinned_pairs`). Run `dockingbird org create` before restarting workers.
- Refused sign-ins on saved tokens or API keys retry cleanly, and `status` reports API key sign-in refusals.
- `cp status` shows each member's running fleet version; compactions carry the agent's brief and current task; an agent stopping itself preserves its last harness state.
- Image code puts check the image base (`CODE_BASE_DIFFERS`).

## v0.15.29 to v0.15.32

- **`dockingbird repo forget PATH` and `repo forget --missing`:** removes one repository record, or all records whose folder no longer exists, from the home's list.
- `dockingbird status` separates waiting deliveries from notices on ended agents, keeps rows visible while restarting, explains why stragglers could not restart on a new engine, and shows model, effort and context immediately after a switch.
- `dockingbird set --switch-code` explains why an agent kept its version; `cp expire` ends fleet sessions whose member credentials expired; browser calls held for verification stay within the harness tool timeout; and messages no longer answer open menus in an agent's screen.
