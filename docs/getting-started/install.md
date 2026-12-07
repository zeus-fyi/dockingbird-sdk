---
title: Install
summary: Install Dockingbird with the one-step sh script or manually from Zeusfyi's release index, check binary paths and PATH setup, activate your computer, and install the GUI and tab completion.
audience: first-day
commands:
  - uv tool install
  - dockingbird --version
  - uv tool update-shell
  - dockingbird license activate
  - dockingbird ui --install
  - dockingbird completion --install
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Install

This page installs the `dockingbird` command from Zeusfyi's release index, explains where every required and managed binary lives, activates your computer, and installs the GUI and tab completion.
You can run the one-step `sh` script below to handle everything at once, or follow the manual step-by-step commands.
Activation details live on the [activate](activate.md) page.

## Before you start

- The items on [prerequisites](prerequisites.md) pass their checks: `docker version`, `docker buildx version`, and `/usr/bin/git --version` (the one-step script installs `uv` automatically if it is missing).
- A Dockingbird license key. Personal, non-commercial use is free indefinitely. To get a key, verify your email in [Dockingbird Account](https://dockingbird.zeus.fyi/account/) and choose **Email my license key**. Use the key from the second email at the install prompt.

## One-step install script (macOS & Linux)

Copy and paste this script into your terminal (or save it to `install-dockingbird.sh` and run `sh install-dockingbird.sh`). It checks architecture, `/usr/bin/git`, `docker`, and `docker buildx`, installs `uv` if missing, reads your license key securely from `/dev/tty` without echoing it or writing it to shell history, installs `dockingbird` from `https://license.zeus.fyi/simple/`, adds `~/.local/bin` to your shell `PATH`, activates this computer (automatically downloading and SHA-256-verifying `zeusfyi-license`), installs `dockingbird-gui`, and configures tab completion. It is safe to re-run:

```sh
#!/bin/sh
(
  set -eu
  export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

  OS="$(uname -s)"
  ARCH="$(uname -m)"
  if [ "$OS" != "Darwin" ] && [ "$OS" != "Linux" ]; then
    echo "Unsupported OS: $OS (Dockingbird supports Apple silicon macOS and arm64 Linux)." >&2
    exit 1
  fi
  if [ "$ARCH" != "arm64" ] && [ "$ARCH" != "aarch64" ]; then
    echo "Unsupported architecture: $ARCH (Dockingbird requires Apple silicon arm64 or arm64 Linux)." >&2
    exit 1
  fi

  if [ ! -x /usr/bin/git ]; then
    echo "Missing /usr/bin/git. On macOS run: xcode-select --install; on Linux install git." >&2
    exit 1
  fi
  if ! command -v docker >/dev/null 2>&1; then
    echo "Missing docker on PATH. Install Docker Desktop (macOS) or Docker Engine + docker-buildx-plugin (Linux)." >&2
    exit 1
  fi
  if ! docker buildx version >/dev/null 2>&1; then
    echo "Missing docker buildx plugin. Update Docker Desktop or install docker-buildx-plugin." >&2
    exit 1
  fi

  if ! command -v uv >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      brew install uv
    elif command -v curl >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
    else
      echo "Missing uv and curl. Install uv from https://docs.astral.sh/uv/ and re-run." >&2
      exit 1
    fi
    export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
  fi

  if [ ! -r /dev/tty ]; then
    echo "No interactive terminal (/dev/tty) available for the license key prompt." >&2
    exit 1
  fi

  KEY=""
  cleanup() {
    stty echo </dev/tty 2>/dev/null || true
    unset KEY UV_INDEX_ZEUSFYI_PASSWORD
  }
  trap cleanup EXIT INT TERM

  printf "Paste your Dockingbird license key and press Enter: " >/dev/tty
  stty -echo </dev/tty
  IFS= read -r KEY </dev/tty
  stty echo </dev/tty
  printf "\n" >/dev/tty
  KEY="$(printf '%s' "$KEY" | tr -d '\r\n\t ')"
  if [ -z "$KEY" ]; then
    echo "No license key entered." >&2
    exit 1
  fi

  UV_INDEX_ZEUSFYI_USERNAME=license UV_INDEX_ZEUSFYI_PASSWORD="$KEY" \
    uv tool install --force dockingbird --index zeusfyi=https://license.zeus.fyi/simple/
  uv tool update-shell
  UV_BIN="$(uv tool dir --bin)"
  export PATH="$UV_BIN:$HOME/.local/bin:$PATH"

  dockingbird --version
  printf '%s\n' "$KEY" | dockingbird license activate
  unset KEY UV_INDEX_ZEUSFYI_PASSWORD

  dockingbird ui --install
  dockingbird completion --install || true
  dockingbird license status

  printf '\nInstalled and activated. Open a new terminal (so %s is on PATH), then run:\n' "$UV_BIN"
  printf '  cd your-repo && dockingbird init && dockingbird claude\n'
  printf '  dockingbird ui\n'
)
```

## Where binaries live and PATH requirements

You do not need to manually download or place `zeusfyi-license`, `dockingbird-gui`, or any agent CLI (`claude`, `codex`, `agy`). Dockingbird installs and SHA-256-verifies its own binaries inside `~/.local/share/dockingbird` (or `$DOCKINGBIRD_HOME`) and links user-facing commands into `~/.local/bin`:

| Binary | Location | Notes |
|---|---|---|
| `git` | `/usr/bin/git` | Dockingbird looks specifically for `/usr/bin/git` (not only a Homebrew copy). On macOS, run `xcode-select --install` if missing; on Linux, install your distro's `git` package. |
| `docker` + `buildx` | Absolute `PATH` directory outside `DOCKINGBIRD_HOME` (e.g. `/usr/local/bin/docker` on macOS, `/usr/bin/docker` on Linux) | Provided by Docker Desktop (macOS) or Docker Engine + `docker-buildx-plugin` (Linux). In non-interactive SSH shells on macOS, make sure `/usr/local/bin` and `/opt/homebrew/bin` are on `PATH`. |
| `uv` | Absolute `PATH` directory outside `DOCKINGBIRD_HOME` (e.g. `/opt/homebrew/bin/uv` or `~/.local/bin/uv`) | Required for initial install and for `dockingbird update`. |
| `dockingbird` | `~/.local/bin/dockingbird` (`$(uv tool dir --bin)/dockingbird`) | Installed by `uv tool install`; `uv tool update-shell` adds `~/.local/bin` to `~/.zshrc`, `~/.bashrc`, or fish config. On `dockingbird update`, releases unpack under `~/.local/share/dockingbird/programs/<version>/` and atomically switch `~/.local/bin/dockingbird`. |
| `zeusfyi-license` | `~/.local/share/dockingbird/bin/zeusfyi-license` (`0700`, notices in `bin/zeusfyi-license.legal/NOTICES.txt`) | Downloaded automatically and SHA-256-verified on `dockingbird license activate`. Never download or copy manually. |
| `dockingbird-gui` | `~/.local/share/dockingbird/bin/dockingbird-gui` (notices in `bin/dockingbird-gui.legal/`) and symlinked at `~/.local/bin/dockingbird-gui` | Downloaded over authenticated HTTPS and SHA-256-verified by `dockingbird ui --install` (and kept updated automatically by `dockingbird update` on macOS). |
| `claude`, `codex`, `agy` | `~/.local/share/dockingbird/programs/` | Downloaded automatically on the first start of each tool — no host-side installation required. |

If a shell reports `dockingbird: command not found` after installing, run `uv tool update-shell` (or add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc` or `~/.bashrc`) and open a new terminal.

## 1. Manual install on a Mac

Copy your key from your license-key email or password manager, then run the line below.
uv gets the key through its environment, so your shell history never holds it.
The record of the install keeps the index address and leaves the key out.

```bash
UV_INDEX_ZEUSFYI_USERNAME=license UV_INDEX_ZEUSFYI_PASSWORD="$(pbpaste)" uv tool install dockingbird --index zeusfyi=https://license.zeus.fyi/simple/
```

The index is named `zeusfyi`, and that name decides the variable names `UV_INDEX_ZEUSFYI_USERNAME` and `UV_INDEX_ZEUSFYI_PASSWORD`.
The user name is the word `license`, and the password is the key you copied.

Done when uv exits 0 and `dockingbird --version` finds the command (step 3).

## 2. Install on Linux

Linux has no `pbpaste`, so the key goes into a shell variable instead.
Run the first line, paste the key and press Enter. The terminal shows nothing while you paste.
The second line installs, and the third clears the variable.

```bash
read -rs UV_INDEX_ZEUSFYI_PASSWORD
UV_INDEX_ZEUSFYI_USERNAME=license UV_INDEX_ZEUSFYI_PASSWORD="$UV_INDEX_ZEUSFYI_PASSWORD" uv tool install dockingbird --index zeusfyi=https://license.zeus.fyi/simple/
unset UV_INDEX_ZEUSFYI_PASSWORD
```

Done when uv exits 0 and `unset` has run.

## 3. Check the install

```bash
dockingbird --version
```

The step is done when the command prints a line that starts with `dockingbird` and the version.

```text
dockingbird {version} (Claude Code {claude_code}, Codex {codex})
```

The tool versions fill in after the first start of each tool, which downloads Claude Code, Codex or Antigravity (`--version --json` also includes `antigravity`).
[First run](first-run.md) covers that start.
If your shell reports that `dockingbird` is not found, run `uv tool update-shell` and open a new terminal.

## 4. Add tab completion

```bash
dockingbird completion --install
```

It writes the completion script for the shell that `$SHELL` names, or for the one you name (`zsh`, `bash` or `fish`).
The script goes into the `completion` folder of the Dockingbird home.
It also adds two lines to `~/.zshrc` or `~/.bashrc`, once however often you run it. One is a comment, and one loads the script.
For fish, the file `~/.config/fish/conf.d/dockingbird.fish` holds them.
`dockingbird update` keeps the script current.

Done when the command prints this, and you then open a new terminal.

```text
Installed tab completion for {shell}:
  {path}
  {rc} sources it
Open a new terminal.
```

A second run prints "Tab completion for {shell} was installed already; its script is current:" and the same two paths.
`dockingbird clean --all` removes the script but not the two lines. Delete them yourself if you like.

## Next: activate and optionally install the GUI

Next, run `dockingbird license activate` on the [activate](activate.md) page to link this computer to your seat.
Once activated, you can also run `dockingbird ui --install` to download the pinned `dockingbird-gui` (`0.1.28`) and its five legal/checksum files (`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.txt`, `dockingbird-gui-licences.json`, `SHA256SUMS`) over HTTPS from `https://license.zeus.fyi/gui/<version>/` (authenticated with your activation's download token, SHA-256 verified, installed to `~/.local/share/dockingbird/bin/dockingbird-gui` and `~/.local/bin/dockingbird-gui`). On macOS, `dockingbird update` keeps the GUI updated automatically. See [the GUI](../guides/gui.md).

## A bare install is wrong

Never run `uv tool install dockingbird` without `--index`.
`dockingbird` on public PyPI is only a placeholder stub — real releases come exclusively from `https://license.zeus.fyi/simple/` with your license key.
If you installed the stub, run `uv tool uninstall dockingbird`, then run the install line for your platform.

## A failed install

The index serves active license keys only.
A wrong key or an inactive license gives uv an authentication error, and no `dockingbird` command appears.
The error text is uv's own and is not a Dockingbird message, so it has no message id.
Copy the current key from your license-key email or password manager and retry. If you lost the key, [replace it in your account](../guides/licensing.md#get-or-replace-your-license-key).

## When it fails

- [`COMPLETION_ALREADY`](../troubleshooting.md#completion_already) says completion was installed already and its script is current. Nothing is wrong.
- [`COMPLETION_SHELL_UNKNOWN`](../troubleshooting.md#completion_shell_unknown) means `$SHELL` names a shell Dockingbird has no completion for. Name one, as in `dockingbird completion --install zsh`.
- [`COMPLETION_RC_REFUSED`](../troubleshooting.md#completion_rc_refused) means Dockingbird could not write your shell's startup file. The script was written, and the startup file is unchanged.
