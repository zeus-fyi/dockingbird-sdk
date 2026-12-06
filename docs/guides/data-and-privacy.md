---
title: Data and privacy
summary: What leaves your computer when you use Dockingbird, where its data is kept, and the commands that show it.
audience: daily
commands:
  - license status
  - egress
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Data and privacy

This page lists what leaves your computer when you use Dockingbird, where each kind of data is kept and how to see it. It lists every kind of traffic the documentation names. For what an agent can reach and what it cannot, see [the security model](../concepts/security-model.md).

## Before you start

- Dockingbird is set up. `dockingbird --version` prints a version.
- You know which egress mode your agents use. `dockingbird egress` prints it.

## What leaves the computer

| Traffic | To whom | When |
|---|---|---|
| The agent's own tool, Claude Code, Codex, Antigravity or OpenCode, sending its requests | Anthropic, OpenAI, Google (Gemini / Vertex AI), the OpenCode provider host (`api.z.ai`, `open.bigmodel.cn`, `dashscope-intl.aliyuncs.com`, `dashscope.aliyuncs.com`, or `openrouter.ai`), a local Docker Model Runner (`local_model`), or the gateway you set with `--base-url` (Claude and Codex) | Whenever an agent works, under your sign-in, API key, per-provider OpenCode key, or Google Cloud ADC |
| The tool's sign-in | The tool's own sign-in hosts | When you sign in |
| Downloads of Claude Code, Codex, Antigravity and OpenCode | Their vendors (OpenCode release archives from GitHub `github.com` / `api.github.com`, verified by SHA-256 and GitHub Sigstore artifact attestation offline) | The first start of each tool, and `dockingbird update` |
| Dockingbird's own releases | Zeusfyi's release index (`https://license.zeus.fyi/simple/`), with this computer's activation download token as the password | `dockingbird update` and `update --check` |
| The Dockingbird GUI (`dockingbird-gui`) and its pinned legal files | Zeusfyi's release server (`https://license.zeus.fyi/gui/<version>/`), authenticated with this computer's activation download token and SHA-256 verified | `dockingbird ui --install` and, on macOS, `dockingbird update` |
| License actions and daily check-ins | Zeusfyi's license server (`https://license.zeus.fyi`) | `license activate`, `license status --refresh`, `license activations`, `license deactivate`, `clean --all` (which gives the seat back first), and a new agent start once more than a day has passed since the last check-in |
| The license client download (`zeusfyi-license`) | Zeusfyi, checked against a SHA-256 Dockingbird pins | The first `license` command or enforced agent start when the client is not yet installed |
| The image build | Pinned public base images and Ubuntu packages, pulled without your login | The first start and a rebuild after an update |
| A fetch or a push of a connection's branch | The hosts of the connections you registered | Only when an agent asks for it and a config names that connection |

Dockingbird pushes no image to a registry, and its own pulls need no login. Licensing sends nothing from a repo or an agent to Zeusfyi. The privacy notice is published at [zeus.fyi/legal/privacy](https://zeus.fyi/legal/privacy), and the end-user license agreement is published at [zeus.fyi/legal/dockingbird-eula](https://zeus.fyi/legal/dockingbird-eula).

### Licensing in this release

Licensing is enforced (`zeusfyi-license 0.1.6`, `LICENSE_GATE_ENFORCED = 1`). When you start a new agent and more than a day has passed since the last check-in, Dockingbird runs a brief check-in with `https://license.zeus.fyi` (a failed check-in never stops a start while the local lease holds). If the license client is not yet present on the computer, an enforced start downloads the pinned `zeusfyi-license` binary and its notices over HTTPS and verifies their SHA-256 checksums. Only new agent starts check the license; `sync`, `stop`, `clean`, `status`, `results`, `read`, `inbox`, `serve`, `update`, `login`, and `ui` are never gated.

### What an agent can send

An agent reaches the network by its egress mode, which you set with [egress and network](egress-and-network.md).

| Mode | What an agent reaches |
|---|---|
| `allowlist` | Its tool's own hosts, the presets and hosts you allow, through a proxy that sees only host names and ports |
| `models` | Its tool's own hosts alone |
| `none` | Nothing, the model API included |
| `full` | The whole network, with no list. This is Dockingbird's default |

Under `full`, a hijacked agent can send out the repo it works on and its own Docker sign-in or key to any host. `dockingbird egress allowlist` closes that for the agents you start afterwards. An agent can read its own tool's sign-in or saved key and cannot change it. It cannot read the other tool's, and nothing it does touches your computer's own sign-in. Your claude.ai connectors, such as Gmail and Drive, never load in an agent in any mode.

## Where data is kept

| Data | Where | Notes |
|---|---|---|
| Your repo's history in each agent's copy | The Docker volume `dockingbird-state` | Never on your computer's disk as a folder you open |
| Sign-ins, saved API keys and Google Cloud ADC | The Docker volumes `dockingbird-home-claude`, `dockingbird-home-codex`, `dockingbird-home-antigravity` and `dockingbird-home-opencode` | A key or ADC file is mode 0600, never in an argument list, a container environment, a log or a file on your computer |
| Files an agent attached | `DOCKINGBIRD_HOME/results/<agent>/` | Mode 0700, files 0600 |
| Each agent's log | `logs/agents/<name>-<stamp>.log` | Dockingbird's own events, never the tool's output |
| Unexpected errors | `logs/dockingbird.log` | Redacted, rotated |
| The license | `license.json` in `DOCKINGBIRD_HOME` | The license document, this computer's id and label, the last check-in, the terms accepted and the download token; mode 0600 |
| Your connections' keys | A Docker volume, never the folder | An agent asks for a fetch or a push, never for the key |
| Links and refs in your checkout | `branch.<branch>.dockingbird` in `.git/config` and `refs/remotes/dockingbird/<branch>` | `clean --all` removes them |

Docker runs every Dockingbird command with its own configuration folder, so your saved registry logins and credential helper are never used. A `proxies` setting of yours reaches every container Dockingbird creates, with any user name and password in the proxy URL.

## How to see it

```bash
dockingbird license status
dockingbird license status --refresh
dockingbird egress
```

`license status` reads the license file with no network. Done when the line prints.

```text
Licensed: {plan}, {seats:seat|seats}, {term}.
```

Message id `LICENSE_SHOWN`. `--refresh` checks in with Zeusfyi first, so it is the one status command that sends something. `dockingbird egress` prints what new agents may reach and whether `egress.toml` sets it.

```text
Egress for new agents: full.
Nothing is set: this is Dockingbird's own default.
```

Message id `EGRESS_SHOWN`. `dockingbird status` repeats it as `Egress for new agents: full`. To remove what Dockingbird made, `dockingbird clean --all` removes the containers, volumes, images and files, and your code stays untouched. See [clean and uninstall](clean-and-uninstall.md).

## When it fails

- [`LICENSE_AUTHORITY_UNAVAILABLE`](../troubleshooting.md#license_authority_unavailable): the license server did not answer.
- [`LICENSE_CLIENT_DIGEST_MISMATCH`](../troubleshooting.md#license_client_digest_mismatch): the downloaded client did not match its pinned checksum; nothing was kept.
- [`EGRESS_FILE_INVALID`](../troubleshooting.md#egress_file_invalid): `egress.toml` cannot be read, so no new agent starts until you fix or reset it.
