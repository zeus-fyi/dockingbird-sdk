---
title: Prerequisites
summary: What a computer needs before Dockingbird installs, with one check for each item.
audience: first-day
commands:
  - docker version
  - docker buildx version
  - uv --version
  - git --version
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Prerequisites

This page lists what a computer needs before Dockingbird installs, and the command that checks each item.
When all four checks pass, go on to [install](install.md).

## Before you start

You need a terminal on the computer that will run Dockingbird, and a license key.
Sign up with your email at [dockingbird.zeus.fyi](https://dockingbird.zeus.fyi) (or open your [account portal](https://dockingbird.zeus.fyi/account/)) to get your key — Dockingbird is free for non-commercial personal usage, with commercial and team seats available through Zeusfyi.

## Supported computers

Dockingbird runs on an Apple silicon Mac or on arm64 Linux.
Intel Macs, x86 Linux and Windows are not supported.
The first start checks the platform before it builds anything.

## 1. Docker

Dockingbird runs every agent in a container and builds its own image, so Docker must answer.

- On a Mac, install Docker Desktop. It shares your home folder by default, which Dockingbird needs, and it includes the buildx plugin.
- On Linux, install Docker Engine and Docker's `docker-buildx-plugin` package.

```bash
docker version
docker buildx version
```

Done when `docker version` answers without an error and `docker buildx version` prints the plugin's version.
Dockingbird starts Docker Desktop itself when it is stopped, so a stopped Docker Desktop is not a failure on a Mac.

## 2. uv

uv installs the `dockingbird` command from Zeusfyi's release index into `~/.local/bin/dockingbird` and powers `dockingbird update`.
It must live in an absolute `PATH` directory outside `~/.local/share/dockingbird` (such as `/opt/homebrew/bin/uv` from `brew install uv` on a Mac, or `~/.local/bin/uv` from Astral's installer). The one-step install script on [install](install.md) installs `uv` automatically if it is missing. Other platforms follow the [uv documentation](https://docs.astral.sh/uv/).

```bash
uv --version
```

Done when uv prints its version.

## 3. git

Dockingbird invokes git specifically at `/usr/bin/git` (not only a Homebrew copy).
On macOS, Xcode Command Line Tools provides `/usr/bin/git` (`xcode-select --install` if missing); on Linux, install your distro's `git` package.
Dockingbird works on a git repository and copies your branch for the agents, so the repo needs a commit on a branch.

```bash
/usr/bin/git --version
```

Done when `/usr/bin/git` prints its version. You do not need to manually install `zeusfyi-license`, `dockingbird-gui`, Claude Code, Codex, Antigravity, or OpenCode on your host — Dockingbird installs and verifies them automatically under `~/.local/share/dockingbird`.

## 4. Disk space and network

The first start builds the image on your computer, with no image to pull from a registry.
It takes about 5 minutes and downloads about 1 GB, once.
The build also fills a folder of Ubuntu packages, `apt-pool`, inside the Dockingbird home, 441 MB once per pinned snapshot.
The home is `~/.local/share/dockingbird` unless `DOCKINGBIRD_HOME` names another folder.
Docker keeps the build cache of Dockingbird's image, shared with every other project's, and `docker builder prune` frees all of it.

The first start of each tool — Claude Code, Codex, Antigravity or OpenCode — then fetches that tool's latest release.
Both downloads need a working network.

## 5. A way to sign in the agents

Claude Code, Codex and Antigravity each need a sign-in, an API key (or Google Cloud ADC for Antigravity); OpenCode uses a per-provider API key (`dockingbird login opencode --provider <id> --api-key`) or no key with a `local_model` on Docker Model Runner.
Dockingbird reads the login Claude Code, Codex or Antigravity (`agy`) already uses on this computer, and keeps a copy.
Without one, the tool shows a sign-in link once at the first start, or you use an API key.
[First run](first-run.md) shows both routes.

## When it fails

- If there is no `docker` command, Dockingbird prints [`DOCKER_NOT_INSTALLED`](../troubleshooting.md#docker_not_installed). Install Docker Desktop on a Mac, or Docker on Linux.
- Docker that has not started in time ends in [`DOCKER_NOT_RUNNING`](../troubleshooting.md#docker_not_running). On Linux, start the service yourself and run the command again.
- The image build needs the buildx plugin, and its absence gives [`DOCKER_BUILDX_MISSING`](../troubleshooting.md#docker_buildx_missing). Update Docker Desktop, or add the `docker-buildx-plugin` package on Linux.
- A home folder with files Dockingbird did not make gives [`HOME_NOT_EMPTY`](../troubleshooting.md#home_not_empty). Point `DOCKINGBIRD_HOME` at an empty or new folder, then retry.
