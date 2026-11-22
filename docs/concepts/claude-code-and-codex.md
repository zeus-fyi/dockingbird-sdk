---
title: Claude Code and Codex
summary: Where the two tools an agent runs differ in Dockingbird, covering sign-in, naming, one-shot forms, API keys, config keys, rules files, versions, and the model and effort recommended for each swarm role on each tool.
audience: first-day
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

Dockingbird runs two coding tools, Claude Code and Codex, and treats them alike wherever it can. This page lists the places where they differ, as the operator guide states them: how each signs in, which flags each takes, and which figures each reports.

## What the two share

Both tools run in a container with their own copy of your branch. Both use the bus, `sync`, trust marks and egress modes in the same way. A config's command runs Claude Code or Codex and never any other program. Everything below is a difference, so a row that is missing is the same for both.

| Topic | Claude Code | Codex |
|---|---|---|
| Start at a terminal | `dockingbird claude` | `dockingbird codex` |
| One-shot form | `dockingbird claude -p "..."`, which a pick-up runs after `--resume <id>` | `dockingbird codex exec "..."`, which a pick-up runs as `exec resume <id>` |
| First sign-in | Its own `claude auth login` runs in the container: open the link, sign in, paste the code | `codex login --device-auth` runs: open the link and enter the one-time code |
| Login reused from your computer | Claude's default profile: a token in `~/.claude/settings.json`, then the Keychain item, then `~/.claude/.credentials.json` | The `auth.json` Codex uses |
| Token from another sign-in | `pbpaste \| dockingbird login claude --oauth-token -` after `claude setup-token` | `cat ~/.codex/auth.json \| dockingbird login codex --auth-json -` |
| API key | `dockingbird login claude --api-key`, an Anthropic key, read through its `apiKeyHelper` | `dockingbird login codex --api-key`, an OpenAI key, taken with `codex login --with-api-key` |
| Gateway for `--base-url` | The origin, to which Claude adds `/v1/...` | A URL that ends in `/v1`, to which Codex adds `/responses` and `/models` |
| Refreshing a sign-in | One live session holds the refresh lease, and the others get a copy without the refresh token | Each session gets the whole `auth.json`, and the last writer wins |
| Your rules file | `--agent-md` and `--claude-md` | `--agent-md` only, because `dockingbird codex --claude-md PATH` is refused |
| `harness_args` in a config | `--model`, `--fallback-model`, `--max-turns` and `--effort` | `--model`, `-m` and `-c model_reasoning_effort=LEVEL` |
| Effort levels | `low`, `medium`, `high`, `xhigh`, `max` | The levels its model takes |
| Effort word checked | By Dockingbird, against those five words, in a config's `harness_args`, in `set --effort` and at a swarm submit | By Codex, at the agent's first request; Dockingbird passes the word as `-c model_reasoning_effort=LEVEL` and refuses only one with `=` in it |
| Compact point | 100K to 1M | Any count of tokens |
| `set` on a running agent | A running Claude gets `/model`, `/effort` and `/autocompact` before its next turn | At a terminal Codex takes no typed command, so `set` names the stop and the pick-up that apply the change |
| Where it reads the skills Dockingbird gives | `~/.claude/skills`, where Claude Code finds personal skills | `~/.agents/skills`, where Codex finds a user's |
| How it lists skills | In its Skill tool and its `/` menu, within 1% of its context window, each description cut at 1,536 characters | For its `$` mention, within 2% of its context window (8,000 characters when it doesn't know the window), each description cut at 1,024 characters; Dockingbird sets its `skills.max_context_tokens` to 10,000 tokens for an agent with skills |
| A `SKILL.md` with no frontmatter `description` | One with no frontmatter is listed among its slash commands | Not listed |
| A skill `set --skills` adds | On the bus it is told `/reload-skills` before its next turn; with its screen running it is typed `/reload-skills` at its next idle prompt; at a terminal its own watcher lists the skill within seconds | On the bus it reads the skill when its next turn starts; with its screen running it reads it again itself at its next idle prompt; at a terminal its own re-read lists it within seconds |
| `pin` | `pin claude 2.1.285`, and `"stable"` is its slower channel | `pin codex 0.162.1` |
| Cost in `status --json` | `result_cost_usd`, Claude Code's own estimate, in US dollars | None, because Codex names no cost |

## Signing in

Dockingbird reuses the Claude and Codex logins already on your computer. The first start that needs one reads it and keeps a copy in the coordinator's store, and `dockingbird login claude --here` does the same on demand. When you quit a first sign-in, the agent ends with `Claude isn't signed in yet. Run dockingbird claude again to sign in.` Codex ends with the same first sentence, then `(If device code login is off, turn it on in ChatGPT's security settings.)`. Both lines add the API key route.

`dockingbird login claude` or `dockingbird login codex` signs in again, for an expired sign-in or another account, and refuses while that tool's agents run. The last login wins, so either form removes that tool's saved API key. `dockingbird logout claude` and `dockingbird logout codex` remove a sign-in and a saved key.

## Names and one-shots

A name belongs to the tool that first used it. `dockingbird codex --as keep7` for a Claude agent is refused, with the step that picks that agent up. A one-shot prints only the tool's answer on stdout. Without a terminal and without a sign-in it refuses and points at `dockingbird login claude`. A script that pipes nothing into a one-shot closes its input with `< /dev/null`, or Codex waits for input that never ends.

## Choosing the tool

`dockingbird start` runs Claude unless `--harness codex` says otherwise. A config's `harness` key takes `claude` or `codex`, defaults to `claude`, and is fixed once set, so `--harness` cannot change it. A swarm role names its `harness` too. Dockingbird downloads each tool into its program store at the first start and keeps the version you pin in `versions.toml`. `dockingbird pin --clear claude` follows the latest release again.

An agent on the bus can move to the other tool after a failed turn, with its conversation, when its `[fallback]` table says so. By default only a turn a safety system refused moves it, and it moves once at most. [Your own commands](../guides/your-own-commands.md#a-fallback-tool) sets the table up.

## Model and effort per role

A swarm role's model and effort come from the project, never from Dockingbird: `[roles.NAME]` in `.dockingbird/project.toml`, your organisation's store (`dockingbird org roles set NAME --harness H --model M --effort E`), the role's own `model` and `effort`, or `fleet submit --set ROLE.model=M --set ROLE.effort=E` for one swarm. [The swarms guide](../guides/swarms.md#choose-each-roles-model-and-effort) recommends a kind of model and an effort for each role. For a project that has set nothing yet, these are the models of each kind for each tool.

| Role | Claude Code model | Codex model | Effort |
|---|---|---|---|
| coordinator | `claude-opus-5-5` | `gpt-6.2-sol` | `xhigh` |
| implementer | `claude-opus-5-5` | `gpt-6.2-sol` | `medium`; `high` for a fix in existing code, concurrency, or a task left to its judgment |
| reviewer | `claude-fable-5-1` | `gpt-6.2-astra` | `high`; `xhigh` for concurrency, security, query generation or ranking, or a large diff |
| tester | `claude-sonnet-5-5` | `gpt-6-luna` | `high`; on Claude Code, `xhigh` when it must judge a flaky or partial result |
| reader | `claude-sonnet-5-5`, or `claude-haiku-5-5` for inventories, extraction and short rewrites | `gpt-6-luna` | `medium`; on Claude Code, `high` for strict instruction following |
| hands | `claude-opus-5-5` | `gpt-6.2-sol` | `max` on Claude Code; `high` on Codex |

The Codex column maps the same kinds onto Codex's models by Codex's own descriptions, so measure it on your work before you rely on it. An account sees the models its plan or API organisation offers, so check Codex's `/model` before a submit. A `[roles.NAME]` table answers a role only when its `harness` is the role's, and the project file holds one table per name. A project that runs both tools keeps the second tool's rows in the store, one row per name and tool.

## What Dockingbird sets in each tool's screen

An agent on the bus can run its tool's own screen while its messages keep arriving. Dockingbird types each message into the prompt itself. The two tools get different settings there.

- Claude Code starts with agent view off. Every Claude agent gets `CLAUDE_CODE_DISABLE_AGENT_VIEW=1` and `disableAgentView` in the settings Dockingbird writes, so agent view, `--bg` and `/background` are not in its screen and a message is never typed into a background session. A repo's or an agent's own settings cannot turn them back on.
- Codex gets a managed configuration with `service_tier = "default"` (standard pricing; overrideable in a `harness_config` file or with `-c service_tier=...`) and `[notice] hide_rate_limit_model_nudge = true`. That notice setting hides the dialog Codex shows near a rate limit to suggest a smaller model, so a message pasted into a screen session no longer answers that dialog instead of reaching the agent.
- Claude tells Dockingbird when a turn begins. Codex does not, so your Enter on text you typed begins the turn until Codex says it is done or its screen stays still for 2 seconds (`TUI_STILL_MS`).
- A Claude turn that took its prompt and then drew nothing for 10 seconds (`TUI_PROMPT_ACCEPT_MS`) with no end signal and no open question gets one Esc. If an end signal follows within `AGENT_STOP_GRACE_S` (8 seconds), the turn ends `interrupted`. Otherwise it ends `failed` with the fault `STALLED` and the words of what Dockingbird saw. The fleet's row then reads `failed`, and `fleet replace` recovers the agent. Codex reports no prompt, so a Codex delivery with no completion signal ends after the same window when nothing was drawn after its paste or the drawing has stayed still.

[The operator guide](../operator-guide.md) has the whole rules under "Its screen" and "Turns and errors".

## What it never does

- It never lends a refresh token to an agent. The copy of a Keychain or login-file sign-in leaves the refresh token out.
- It never answers the trust question of a tool for a checkout you marked untrusted. Claude may ask once per repo, and Codex shows its folder notice each time.
- It never sums the figures a tool reports. Each `result_*` value is the tool's own.
- It never lets `--claude-md` reach Codex, which does not read `CLAUDE.md` at startup.
- It never accepts a `harness_args` flag outside the lists in the table.

## The picture

```mermaid
flowchart LR
  cmd["Your command"] --> pick{"Which tool?"}
  pick -->|"claude, start, config harness claude"| claude["Claude Code in a container"]
  pick -->|"codex, start --harness codex, config harness codex"| codex["Codex in a container"]
  store["Coordinator store: sign-in or API key"] -->|"link and pasted code, or key"| claude
  store -->|"device code, or key"| codex
```

Text alternative. Your command picks the tool: `claude`, a plain `start` and a config with `harness = "claude"` run Claude Code, and `codex`, `start --harness codex` and a config with `harness = "codex"` run Codex. Each tool runs in its own container. The coordinator's store holds the sign-in or API key, and each agent asks it for its own tool's credential at start.

## Guides that use it

| Guide | What it adds |
|---|---|
| [Sign-in and API keys](../guides/sign-in-and-api-keys.md) | Signs in, signs out and saves a key for either tool. |
| [The daily loop](../guides/daily-loop.md) | Starts either tool at a terminal and picks an agent up by name. |
| [Delegating tasks](../guides/delegating-tasks.md) | Runs a one-shot and uses `set`. |
| [Your own commands](../guides/your-own-commands.md) | Fixes `harness` and `harness_args` in a config. |
| [Updates](../guides/updates.md) | Pins a tool version. |
| [Trust and repo settings](../guides/trust-and-repo-settings.md) | Decides what each tool loads from a repo. |
