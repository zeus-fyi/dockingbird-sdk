---
title: Claude Code, Codex, Antigravity and OpenCode
summary: Where the four tools an agent runs differ in Dockingbird (Claude Code, Codex, Antigravity for Gemini and OpenCode), covering sign-in, API keys, per-provider OpenCode keys, Google Cloud ADC, naming, one-shot forms, config keys, rules files, versions, and the model and effort recommended for each swarm role on each tool.
audience: first-day
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

Dockingbird runs four coding tools — Claude Code, Codex, Antigravity (`agy`, for Gemini and Google Cloud models) and OpenCode (`opencode`, for hosted providers and local models) — and treats them alike wherever it can. This page lists the places where they differ, as the operator guide states them: how each signs in, which flags each takes, and which figures each reports.

## What the four share

All four tools run in a container with their own copy of your branch and use the bus, `sync` and egress modes in the same way. Claude Code, Codex and Antigravity also share harness config files and cross-harness fallback; OpenCode has neither (see the table). A config's command runs Claude Code, Codex, Antigravity or OpenCode and never any other program. Everything below is a difference, so a row that is missing is the same for all four. A dash in the OpenCode column means this page does not document that behaviour for OpenCode.

| Topic | Claude Code | Codex | Antigravity (`agy` / Gemini) | OpenCode (`opencode`) |
|---|---|---|---|---|
| Start at a terminal | `dockingbird claude` | `dockingbird codex` | `dockingbird agy` | `dockingbird opencode -- --model PROVIDER/MODEL` (`--as NAME`, `--new`, `--egress` and the other flags go before `--`) |
| One-shot form | `dockingbird claude -p "..."`, which a pick-up runs after `--resume <id>` | `dockingbird codex exec "..."`, which a pick-up runs as `exec resume <id>` | `dockingbird start --harness agy "task"` on the bus (or `--no-screen` for headless stream form, resuming via `--conversation <id>`) | `dockingbird start --bus --harness opencode -- --model PROVIDER/MODEL` on the bus, or the model in a session config or swarm role |
| First sign-in | Its own `claude auth login` runs in the container: open the link, sign in, paste the code | `codex login --device-auth` runs: open the link and enter the one-time code | `dockingbird login agy` runs `agy`'s paste-code OAuth flow inside the login container | `dockingbird login opencode --provider <id> --api-key` saves one provider's key; no key is needed for a `local_model` |
| Login reused from your computer (`--here`) | Claude's default profile: a token in `~/.claude/settings.json`, then the Keychain item, then `~/.claude/.credentials.json` | The `auth.json` Codex uses | `agy`'s OAuth token from the macOS Keychain (`go-keyring`) or `~/.gemini/antigravity-cli/antigravity-oauth-token` | Not supported (`--here` and an interactive OAuth login container are refused) |
| Credential imported from stdin | `pbpaste \| dockingbird login claude --oauth-token -` after `claude setup-token` | `cat ~/.codex/auth.json \| dockingbird login codex --auth-json -` | `cat adc.json \| dockingbird login agy --adc -` for Google Cloud ADC (`authorized_user`, `service_account`, `external_account`, `impersonated_service_account`) | None |
| API key | `dockingbird login claude --api-key`, an Anthropic key, read through its `apiKeyHelper` | `dockingbird login codex --api-key`, an OpenAI key, taken with `codex login --with-api-key` | `dockingbird login agy --api-key`, a Gemini API key (`GEMINI_API_KEY`, probed against `generativelanguage.googleapis.com`) | `dockingbird login opencode --provider <id> --api-key`, for one of seven hosted providers: `zai`, `zai-coding-plan`, `zhipuai`, `zhipuai-coding-plan`, `alibaba`, `alibaba-cn`, `openrouter`; each agent gets only its model's provider key |
| Gateway for `--base-url` | The origin, to which Claude adds `/v1/...` (admitted in `models` and `allowlist` proxy egress modes) | A URL that ends in `/v1`, to which Codex adds `/responses` and `/models` (admitted in `models` and `allowlist` proxy egress modes) | Not supported (`--base-url` is refused) | Not supported (`--base-url` is refused) |
| Refreshing a sign-in | One live session holds the refresh lease, and the others get a copy without the refresh token | Each session gets the whole `auth.json`, and the last writer wins | Each session keeps `agy`'s sign-in whole with its refresh token (last writer wins) so containers refresh short-lived access tokens themselves | Not applicable: a saved API key is not refreshed |
| Your rules file | `--agent-md` and `--claude-md` | `--agent-md` only, because `dockingbird codex --claude-md PATH` is refused | `--agent-md` only, because `dockingbird agy --claude-md PATH` is refused | `--agent-md` only, because `dockingbird opencode --claude-md PATH` is refused; Dockingbird's built-in rules and the repository's `AGENTS.md` load by path with project `opencode.json` disabled |
| `harness_args` in a config | `--model`, `--fallback-model`, `--max-turns` and `--effort` | `--model`, `-m` and `-c model_reasoning_effort=LEVEL` | `--model` and `--effort` | `--model PROVIDER/MODEL`, with the effort as a `#low`, `#medium` or `#high` suffix |
| `harness_config` file | `settings.json` | `config.toml` | `settings.json` (JSON object; strips six reserved keys: `modelProvider`, `customModelsConfig`, `gcp`, `sandboxProxy`, `trustedWorkspaces`, `statusLine`) | None: `--harness-config` is refused (`OPENCODE_LATER`) |
| Effort levels | `low`, `medium`, `high`, `xhigh`, `max` | The levels its model takes | `low`, `medium`, `high`, `xhigh`, `max` (avoid pairing a suffixed model slug like `gemini-3.8-flash-low` with a conflicting `--effort`) | `low`, `medium`, `high`, passed as a `#<effort>` variant of the model |
| Effort word checked | By Dockingbird, against those five words, in a config's `harness_args`, in `set --effort` and at a swarm submit | By Codex, at the agent's first request; Dockingbird passes the word as `-c model_reasoning_effort=LEVEL` and refuses only one with `=` in it | By Dockingbird, against those five words, in `harness_args`, `set --effort` and at a swarm submit; passed to `agy` as `--effort` | Only `low`, `medium` and `high` are accepted |
| Compact point (`--compact-at`) | 100K to 1M, or `auto` | Any count of tokens, or `auto` | 100K to 1M, or `auto` (passed to `agy` as `AGY_CLI_AUTO_COMPACT_OVERRIDE`) | None: `--compact-at` is refused |
| `set` on a running agent | A running Claude gets `/model`, `/effort` and `/autocompact` before its next turn | At a terminal Codex takes no typed command, so `set` names the stop and the pick-up that apply the change | On the bus, next-turn pickup in stream mode or relaunch in screen mode; at a terminal `set` names the stop and pick-up | `set --model` keeps the agent on its own provider (`SET_OPENCODE_PROVIDER` refuses another provider's model) |
| Where it reads the skills Dockingbird gives | `~/.claude/skills`, where Claude Code finds personal skills | `~/.agents/skills`, where Codex finds a user's | `~/.agents/skills` | —, not documented on this page |
| How it lists skills | In its Skill tool and its `/` menu, within 1% of its context window, each description cut at 1,536 characters | For its `$` mention, within 2% of its context window (8,000 characters when it doesn't know the window), each description cut at 1,024 characters; Dockingbird sets its `skills.max_context_tokens` to 10,000 tokens for an agent with skills | From `~/.agents/skills` on turn start | —, not documented on this page |
| A `SKILL.md` with no frontmatter `description` | One with no frontmatter is listed among its slash commands | Not listed | Not listed | —, not documented on this page |
| A skill `set --skills` adds | On the bus it is told `/reload-skills` before its next turn; with its screen running it is typed `/reload-skills` at its next idle prompt; at a terminal its own watcher lists the skill within seconds | On the bus it reads the skill when its next turn starts; with its screen running it reads it again itself at its next idle prompt; at a terminal its own re-read lists it within seconds | Read on the next turn | —, not documented on this page |
| `pin` | `pin claude 2.1.285`, and `"stable"` is its slower channel | `pin codex 0.162.1` | `pin agy VERSION` (holds the installed copy; no `"stable"` channel) | A version in `versions.toml`; no `"stable"` channel, so a `stable` pin is refused |
| Cost in `status --json` | `result_cost_usd`, Claude Code's own estimate, in US dollars | None, because Codex names no cost | None, because `agy` reports `cost_usd` unknown | None: `status` shows no cost and no context-window figures for OpenCode |

## Signing in

Dockingbird reuses the Claude, Codex and Antigravity logins already on your computer (OpenCode has none to reuse: it signs in with a per-provider API key). The first start that needs one reads it and keeps a copy in the coordinator's store, and `dockingbird login claude --here`, `dockingbird login codex --here` or `dockingbird login agy --here` does the same on demand. When you quit a first sign-in, the agent ends with `Claude isn't signed in yet. Run dockingbird claude again to sign in.` Codex ends with the same first sentence, then `(If device code login is off, turn it on in ChatGPT's security settings.)`. Both lines add the API key route.

`dockingbird login claude`, `dockingbird login codex` or `dockingbird login agy` signs in inside Dockingbird's login container, for an expired sign-in or another account, and refuses while that tool's agents run. For Antigravity you can also store a Gemini API key (`dockingbird login agy --api-key`) or import Google Cloud Application Default Credentials (`cat adc.json | dockingbird login agy --adc -`). The last login wins, so a new sign-in replaces a saved API key and vice versa. `dockingbird logout claude`, `dockingbird logout codex` and `dockingbird logout agy` remove a sign-in and a saved key.

OpenCode signs in with one API key per provider: `dockingbird login opencode --provider <id> --api-key`, where `<id>` is `zai`, `zai-coding-plan`, `zhipuai`, `zhipuai-coding-plan`, `alibaba`, `alibaba-cn` or `openrouter`. `--here`, an interactive OAuth login container and `--base-url` are not supported for OpenCode. An agent running a `local_model` on Docker Model Runner vLLM (`dockingbird-local/<tag>`) needs no key. `dockingbird logout opencode --provider <id>` removes one provider's key, `dockingbird logout opencode` removes every OpenCode key, and `dockingbird status` lists the providers that have a saved key.

## Names and one-shots

A name belongs to the tool that first used it. `dockingbird codex --as keep7` for a Claude agent is refused, with the step that picks that agent up. A one-shot prints only the tool's answer on stdout. Without a terminal and without a sign-in it refuses and points at `dockingbird login claude`. A script that pipes nothing into a one-shot closes its input with `< /dev/null`, or Codex waits for input that never ends.

## Choosing the tool

`dockingbird start` runs Claude unless `--harness codex`, `--harness agy` or `--harness opencode` says otherwise (the legacy alias `antigravity` is also accepted on the CLI). A config's `harness` key takes `claude`, `codex`, `antigravity` or `opencode` (`agy` is the CLI command while `antigravity` is the harness name in TOML), defaults to `claude`, and is fixed once set, so `--harness` cannot change it. A swarm role names its `harness` too. Dockingbird downloads each tool into its program store at the first start and keeps the version you pin in `versions.toml`. `dockingbird pin --clear claude` follows the latest release again.

An agent on the bus can move to another tool after a failed turn, with its conversation, when its `[fallback]` table says so — all six directed pairs across `claude`, `codex` and `antigravity` are supported. OpenCode has no fallback, to it or from it (`OPENCODE_LATER`). By default only a turn a safety system refused moves it, and it moves once at most. [Your own commands](../guides/your-own-commands.md#a-fallback-tool) sets the table up.

## Model and effort per role

A swarm role's model and effort come from the project, never from Dockingbird: `[roles.NAME]` in `.dockingbird/project.toml`, your organisation's store (`dockingbird org roles set NAME --harness H --model M --effort E`), the role's own `model` and `effort`, or `fleet submit --set ROLE.model=M --set ROLE.effort=E` for one swarm. [The swarms guide](../guides/swarms.md#choose-each-roles-model-and-effort) recommends a kind of model and an effort for each role. For a project that has set nothing yet, these are starting points for each tool.

| Role | Claude Code model | Codex model | Antigravity (Gemini) model | Effort |
|---|---|---|---|---|
| coordinator | `claude-opus-5-5` | `gpt-6.2-sol` | `gemini-4-neon-high` (`high`) | `xhigh` (Claude/Codex); `high` (Antigravity) |
| implementer | `claude-opus-5-5` | `gpt-6.2-sol` | `gemini-4-neon-high` (`high`) | `medium`; `high` for a fix in existing code, concurrency, or a task left to its judgment |
| reviewer | `claude-fable-5-1` | `gpt-6.2-astra` | `gemini-4-neon-high` (`high`) | `high`; `xhigh` for concurrency, security, query generation or ranking, or a large diff |
| tester | `claude-sonnet-5-5` | `gpt-6-luna` | `gemini-3.8-flash-low` (`low`) | `high` (Claude/Codex; `xhigh` on Claude when judging a flaky or partial result); `low` (Antigravity) |
| reader | `claude-sonnet-5-5`, or `claude-haiku-5-5` for inventories, extraction and short rewrites | `gpt-6-luna` | `gemini-3.8-flash-low` (`low`) | `medium` (Claude/Codex; `high` on Claude for strict instruction following); `low` (Antigravity) |

OpenCode has no column here because Dockingbird ships no default OpenCode model picks: set `[roles.<kind>]` with `harness = "opencode"`, or run `dockingbird org roles set <kind> --harness opencode --model <provider>/<model> --effort <effort>`, and measure the pick on your workload. The Codex and Antigravity columns are starting points without full eval parity, so measure them on your work before relying on them. An account sees the models its plan or API organisation offers: check Codex's `/model` or `agy models` on your host before a submit. For Antigravity, do not pair a suffixed model slug with a conflicting `--effort` (for example `--model gemini-3.8-flash-low --effort high`, which `agy` rejects as `invalid_request`); use an unsuffixed family slug with `--effort` or match the effort the slug names. A `[roles.NAME]` table answers a role only when its `harness` is the role's, and the project file holds one table per name. A project that runs more than one tool keeps the other tools' rows in the store, one row per name and tool.

## What Dockingbird sets in each tool's screen

An agent on the bus runs its tool's own screen by default while its messages keep arriving (pass `--no-screen` on `dockingbird start` or a config command to run in headless stream form instead). Dockingbird types each message into the prompt itself. The tools get different settings there.

- Claude Code starts with agent view off and model/refusal fallback disabled. Every Claude agent gets `CLAUDE_CODE_DISABLE_AGENT_VIEW=1` and `disableAgentView` in the settings Dockingbird writes, plus `CLAUDE_CODE_NO_MODEL_FALLBACK=1` and `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` in `env` above a repo's own settings (a config's own settings file cannot override either). Agent view, `--bg` and `/background` stay off so a message is never typed into a background session, and when a safety system refuses a response, Claude Code retries once on the same model and ends the turn rather than silently switching models or pausing on a "Session paused" prompt. Screen-form refusals are classed `refusal` (reading up to 8 MiB from the transcript tail so `[fallback.on]` rules trigger reliably, and a viewer's Esc or Ctrl-C while an unclassified failure finishes still preserves `failed`), and multi-line or long pasted deliveries wrapped in `<pasted_content>` blocks on Claude Code 2.1.333+ are unwrapped before prompt-acceptance matching so they do not fail as `NOT_TAKEN`.
- Codex gets a managed configuration with `service_tier = "default"` (standard pricing; overrideable in a `harness_config` file or with `-c service_tier=...`) and `[notice] hide_rate_limit_model_nudge = true`. That notice setting hides the dialog Codex shows near a rate limit to suggest a smaller model, so a message pasted into a screen session no longer answers that dialog instead of reaching the agent. On Codex `0.171.0` and later, screen-mode bus sessions also write `[features] hooks = false` and `[tui] resume_cwd = "current"` so remote plugin hook caches do not block resumed TUIs on a `Hooks need review` modal (screenless bus and terminal Codex sessions leave `[features] hooks` untouched).
- Antigravity gets managed settings in `$HOME/.gemini/antigravity-cli/settings.json` (`trustedWorkspaces`, `showTips: false`, `showFeedbackSurvey: false`, `notifications: false`, `artifactReviewPolicy: "always-proceed"`, `toolPermission: "always-proceed"`, Dockingbird's `statusLine`, plus `altScreenMode: "never"` and `runningLightSpeed: "off"` in screen mode) and managed hooks in `$HOME/.gemini/config/hooks.json` for question capture, turn signals and post-compaction task injection.
- OpenCode runs with `OPENCODE_DISABLE_PROJECT_CONFIG=1` and `OPENCODE_DISABLE_CLAUDE_CODE=1`, so plugins and MCP servers in a repository's `opencode.json` never execute inside the container, while Dockingbird's built-in rules and the repository's `AGENTS.md` still load by path. Its managed MCP server sets `codemode: false`, so the bus tools appear as `dockingbird_<tool>`. Dockingbird verifies each OpenCode release archive by SHA-256 and by GitHub Sigstore artifact attestation, offline, before extracting it.
- Claude and Antigravity tell Dockingbird when a turn begins. Codex does not, so your Enter on text you typed begins the turn until Codex says it is done or its screen stays still for 2 seconds (`TUI_STILL_MS`).
- A Claude turn that took its prompt and then drew nothing for 10 seconds (`TUI_PROMPT_ACCEPT_MS`) with no end signal and no open question gets one Esc. If an end signal follows within `AGENT_STOP_GRACE_S` (8 seconds), the turn ends `interrupted`. Otherwise it ends `failed` with the fault `STALLED` and the words of what Dockingbird saw. The fleet's row then reads `failed`, and `fleet replace` recovers the agent. Codex reports no prompt, so a Codex delivery with no completion signal ends after the same window when nothing was drawn after its paste or the drawing has stayed still.

[The operator guide](../operator-guide.md) has the whole rules under "Its screen" and "Turns and errors".

## What it never does

- For Claude Code, it never lends a refresh token to an agent: the copy of a Keychain or login-file sign-in leaves the refresh token out. (Codex and Antigravity keep their sign-in file whole so containers refresh it, and `fleet hosts set` `login_push` stays Codex-only so Google OAuth refresh tokens never leave the host.)
- It never answers the trust question of a tool for a checkout you marked untrusted. Claude may ask once per repo, and Codex shows its folder notice each time.
- It never sums the figures a tool reports. Each `result_*` value is the tool's own.
- It never lets `--claude-md` reach Codex or Antigravity, neither of which reads `CLAUDE.md` at startup.
- It never lends an OpenCode agent more than its own model's provider key.
- It never accepts a `harness_args` flag outside the lists in the table.

## The picture

```mermaid
flowchart LR
  cmd["Your command"] --> pick{"Which tool?"}
  pick -->|"claude, start, config harness claude"| claude["Claude Code in a container"]
  pick -->|"codex, start --harness codex, config harness codex"| codex["Codex in a container"]
  pick -->|"agy, start --harness agy, config harness antigravity"| agy["Antigravity (Gemini) in a container"]
  pick -->|"opencode, start --harness opencode, config harness opencode"| opencode["OpenCode in a container"]
  store["Coordinator store: sign-in, API key, ADC, or per-provider key"] -->|"link and pasted code, or key"| claude
  store -->|"device code, or key"| codex
  store -->|"OAuth, Gemini API key, or Google Cloud ADC"| agy
  store -->|"per-provider API key, or none for a local model"| opencode
```

Text alternative. Your command picks the tool: `claude`, a plain `start` and a config with `harness = "claude"` run Claude Code; `codex`, `start --harness codex` and a config with `harness = "codex"` run Codex; `agy`, `start --harness agy` and a config with `harness = "antigravity"` run Antigravity (`agy` / Gemini); and `opencode`, `start --harness opencode` and a config with `harness = "opencode"` run OpenCode. Each tool runs in its own container. The coordinator's store holds the sign-in, API key, Google Cloud ADC or per-provider OpenCode key, and each agent asks it for its own tool's credential at start.

## Guides that use it

| Guide | What it adds |
|---|---|
| [Sign-in and API keys](../guides/sign-in-and-api-keys.md) | Signs in, signs out, saves a key or imports Google Cloud ADC for any tool. |
| [The daily loop](../guides/daily-loop.md) | Starts any tool at a terminal and picks an agent up by name. |
| [Delegating tasks](../guides/delegating-tasks.md) | Starts bus agents, runs one-shots and uses `set`. |
| [Your own commands](../guides/your-own-commands.md) | Fixes `harness`, `harness_args`, `harness_config` and `[fallback]` in a config. |
| [Updates](../guides/updates.md) | Pins a tool version. |
| [Trust and repo settings](../guides/trust-and-repo-settings.md) | Decides what each tool loads from a repo. |
