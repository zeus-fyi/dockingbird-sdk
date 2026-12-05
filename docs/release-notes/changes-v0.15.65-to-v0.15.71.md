---
title: Dockingbird changes from v0.15.65 to v0.15.71
summary: One page of the customer-facing changes in each release from v0.15.65 to v0.15.71, newest first, covering dockingbird agy, structured waits, dockingbird docs and ask, Claude model-fallback suppression, bus_request job summaries, authenticated HTTPS GUI downloads, zeusfyi-license 0.1.6, and active license enforcement.
audience: daily
commands:
  - dockingbird agy
  - dockingbird wait
  - dockingbird docs
  - dockingbird ask
  - dockingbird ui --install
  - dockingbird license activate
  - dockingbird update
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Dockingbird changes from v0.15.65 to v0.15.71

This page lists the customer-facing changes across releases v0.15.65 through v0.15.71, newest first. Earlier releases are on [v0.15.29 to v0.15.64](changes-v0.15.29-to-v0.15.64.md), [v0.7.0 to v0.15.28](changes-v0.7.0-to-v0.15.28.md) and [v0.6.5](v0.6.5.md); [the next release's draft](next.md) holds unreleased changes. [Updates](../guides/updates.md) explains `dockingbird update`, and [Commands](../reference/commands.md) lists every argument.

## v0.15.71

- **Release security policy (`RUSTSEC-2026-0620`):** recorded a dated OSV policy exception for `RUSTSEC-2026-0620` (`curve25519-dalek` 5.0.0 in `zeusfyi-license` 0.1.6), which affects only the `x86_64` AVX-512 backend while Dockingbird ships ARM64-only (`aarch64-apple-darwin` and `aarch64-unknown-linux-musl`) binaries. See [stable notes for v0.15.71](../stable-notes/v0.15.71.md).

## v0.15.70

- **Authenticated HTTPS GUI downloads (`dockingbird-gui` `0.1.26`):** package-index installs now download `dockingbird-gui` and its five pinned legal and checksum files (`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.txt`, `dockingbird-gui-licences.json`, and `SHA256SUMS`) over HTTPS from `https://license.zeus.fyi/gui/<version>/` authenticated with your activation's download token (no `git` required), validating every SHA-256 digest before installing atomically on `dockingbird ui --install` and macOS `dockingbird update`.
- **`zeusfyi-license` `0.1.6` and active license enforcement:** pins `zeusfyi-license` `0.1.6` (macOS and Linux arm64 binaries and notices) and enables license enforcement by default for new agent starts (`start`, `claude`, `codex`, `agy`, `harbor run`, `harbor baseline`, and native launchers). Sign up with email at [dockingbird.zeus.fyi](https://dockingbird.zeus.fyi) (free for personal, non-commercial use) and run `dockingbird license activate`. Work-recovery and management commands (`sync`, `stop`, `clean`, `status`, `update`, `login`, `ui`, `docs`, `ask`) stay ungated.
- **Compact `bus_request` job summaries (no `CONTENT_TOO_LARGE` after queueing):** `bus_request`, `bus_request_status`, and `bus_request_cancel` now return a compact job summary (`job_id`, `state`, `created_at`, `connection_id`, `operation`, `resource`) and never echo `parameters`. A `bus_request` answer that still would not fit the response line is cut to `job_id`, `state`, and `idempotency_key`, so a queued request never fails with `CONTENT_TOO_LARGE` (`RPC_RESULT_TOO_LARGE`). Resending with the same `idempotency_key` returns the same job.

## v0.15.69

- **Claude agents keep their chosen model:** every Claude session Dockingbird starts now receives `CLAUDE_CODE_NO_MODEL_FALLBACK=1` and `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` in managed settings above repo settings (a config's own settings file cannot override either). On a safety refusal, Claude Code retries once on the same model and ends the turn instead of silently switching models or hanging on a "Session paused" prompt.
- **Reliable `refusal` classification for `[fallback.on]`:** the screen hook now reads up to 8 MiB from the transcript tail (`CLAUDE_TURN_TAIL_BYTES_MAX`), and unclassified failures are classified from the transcript after Claude finishes writing its rows, so `[fallback.on]` refusal rules trigger reliably. Pressing Esc or Ctrl-C while a failure awaits classification preserves `failed` instead of downgrading the turn to `interrupted`.

## v0.15.68

- **Offline documentation search, grounded Q&A, and `bus_docs`:** adds `dockingbird docs` for instant offline BM25 search over the bundled customer docs (`--list`, `--top`, `--audience`, `--section`, `--json`), `dockingbird ask` to synthesize concise cited answers via configured API keys or a local `claude`/`codex`/`agy` CLI (falling back cleanly to `--offline` sections), and the read-only `bus_docs` MCP tool in the `bus` and `full` tool sets so sandboxed agents can search the same docs offline. See [Search the docs](../search.md).
- **Compact `dockingbird -h` for globally added configs:** globally added configs (`dockingbird config add`) now appear on `dockingbird -h` as one summary row (`N added commands (dockingbird config list)`) while repository `.dockingbird/` commands stay listed in full and `dockingbird config list` keeps every command and its notices. Relative and parenthesized config paths wrap cleanly without breaking mid-path.

## v0.15.67

- **Structured waiting (`dockingbird wait`, `bus_wait`, `fleet_wait`, `agent_wait`):** adds `--until message|done|actionable`, `--kind KINDS`, `--phase PHASES`, and `--exclude-phase PHASES` (with matching MCP filter arguments) so operators, scripts, and coordinators can wait for work completion or actionable events without waking on progress heartbeats or transient screen-hold notices. Skipped rows remain unread in the inbox and are counted in `skipped_count`.
- **Structured wait `--json` and exit code 124:** `wait --json` now carries `outcome`, `agent`, `session_id`, `elapsed_s`, `skipped_count`, `turn`, and `delivery`. Plain `dockingbird wait` (and `--until message` alone) keeps exit `0` on timeout; structured waits exit `124` on timeout.

## v0.15.66

- **Claude Code 2.1.333+ `<pasted_content>` unwrap:** unwraps `<pasted_content id="...">` blocks and reverses neutralized paste-tag escapes before prompt-acceptance matching on screen-form Claude turns, fixing `NOT_TAKEN` failures on multi-line and long pasted deliveries.

## v0.15.65

- **`dockingbird agy` primary CLI:** promotes `dockingbird agy` to the primary Everyday command for Antigravity (`dockingbird agy`, `dockingbird login agy`, `dockingbird logout agy`, `dockingbird start --harness agy`, `--fallback agy`, `dockingbird org roles --harness agy`, and shell completions), while keeping the legacy `antigravity` subcommand and harness flag value as backwards-compatible aliases and keeping TOML `harness = "antigravity"` and JSON `fields["tool"] = "antigravity"`.
