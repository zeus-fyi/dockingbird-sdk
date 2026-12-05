---
title: Install
summary: Install the dockingbird command from Zeusfyi's release index with a license key, and check that it runs.
audience: first-day
commands:
  - uv tool install
  - dockingbird --version
  - uv tool update-shell
  - dockingbird completion --install
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Install

This page installs the `dockingbird` command from Zeusfyi's release index, checks that it runs, and adds tab completion.
Activation comes next, on the [activate](activate.md) page.

## Before you start

- The items on [prerequisites](prerequisites.md) pass their checks: `docker version`, `docker buildx version`, `uv --version` and `git --version`.
- A license key obtained after signing up with your email at [dockingbird.zeus.fyi](https://dockingbird.zeus.fyi) (free for non-commercial personal usage). The release index serves active license keys only.

## 1. Install on a Mac

Copy your key from your sign-up email (or your [account portal](https://dockingbird.zeus.fyi/account/)), then run the line below.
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
Once activated, you can also run `dockingbird ui --install` to download the pinned `dockingbird-gui` (`0.1.26`) and its five legal/checksum files (`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.txt`, `dockingbird-gui-licences.json`, `SHA256SUMS`) over HTTPS from `https://license.zeus.fyi/gui/<version>/` (authenticated with your activation's download token, SHA-256 verified, installed to `~/.local/share/dockingbird/bin/dockingbird-gui` and `~/.local/bin/dockingbird-gui`). On macOS, `dockingbird update` keeps the GUI updated automatically. See [the GUI](../guides/gui.md).

## A bare install is wrong

Never run `uv tool install dockingbird` without `--index`.
`dockingbird` on public PyPI is only a placeholder stub — real releases come exclusively from `https://license.zeus.fyi/simple/` with your license key.
If you installed the stub, run `uv tool uninstall dockingbird`, then run the install line for your platform.

## A failed install

The index serves active license keys only.
A wrong key or an inactive license gives uv an authentication error, and no `dockingbird` command appears.
The error text is uv's own and is not a Dockingbird message, so it has no message id.
Copy the key from your sign-up email or [account portal](https://dockingbird.zeus.fyi/account/) again and run the install line again.

## When it fails

- [`COMPLETION_ALREADY`](../troubleshooting.md#completion_already) says completion was installed already and its script is current. Nothing is wrong.
- [`COMPLETION_SHELL_UNKNOWN`](../troubleshooting.md#completion_shell_unknown) means `$SHELL` names a shell Dockingbird has no completion for. Name one, as in `dockingbird completion --install zsh`.
- [`COMPLETION_RC_REFUSED`](../troubleshooting.md#completion_rc_refused) means Dockingbird could not write your shell's startup file. The script was written, and the startup file is unchanged.
