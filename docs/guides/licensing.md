---
title: Licensing
summary: Activate a computer, read its status, list and free seats, move a seat to a new laptop, give a seat back, and read each license message.
audience: first-day
commands:
  - license activate
  - license status --refresh
  - license activations --release
  - license deactivate
  - clean --all
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Licensing

Take a seat, read it, free it, move it to a new laptop, give it back. Each of those is one command under `dockingbird license`, and each is below with the line it prints when it worked. After them come offline behavior and a table of every license message. Licensing is enforced (`zeusfyi-license 0.1.6`, `LICENSE_GATE_ENFORCED = 1`): new agent starts require an active license, while running agents and commands that inspect, sync, or stop work are never gated.

## Get or replace your license key

A Personal license is free indefinitely for individual, non-commercial use. It covers one person on up to three computers. Commercial use requires a commercial license from Zeusfyi.

1. Open [Dockingbird Account](https://dockingbird.zeus.fyi/account/) and enter your email address.
2. Enter the eight-digit sign-in code in the same browser to verify your email.
3. Choose **Email my license key**. The key arrives in a separate email. You can also copy it from the page while it is displayed. Save it in your password manager.

If you lose your key, check the license-key email or your password manager. To replace it, open your account, choose **Rotate key**, then **Confirm rotation**. The old key stops working immediately. The portal displays the replacement once and emails it to your verified address. Your linked computers keep their slots.

## Before you start

- Dockingbird is installed. Check with `dockingbird --version`, which prints a version. If it is not, see [install fails](../troubleshooting/install-fails.md).
- You have your saved license key or the license-key email.
- The computer can reach the license server. The first `dockingbird license` command or enforced agent start downloads the pinned `zeusfyi-license` (`0.1.6`) binary and its notices from it, so an offline first run stops with `LICENSE_AUTHORITY_UNAVAILABLE` or `LICENSE_CLIENT_UNAVAILABLE`.

## What a seat is

A seat is one person. That person may link up to three computers simultaneously, for example a laptop, a desktop and a cloud VM. A license with 10 seats admits 30 computers. Attempting to link a 4th computer on a 1-seat license is refused (`LICENSE_SEATS_FULL` / `SEATS_FULL`), naming the 3 linked computers so you can release one with `dockingbird license activations --release ID` or from [Dockingbird Account](https://dockingbird.zeus.fyi/account/).

A second Dockingbird home on the same computer shares that computer's link. Agents, containers and repos are never counted. A computer rebuilt with a new identifier counts as a new computer each time. That covers a re-imaged VM, a cloud instance recreated on each deploy, and a container or CI runner with no machine id.

Licensing only gates new agent starts (`claude`, `codex`, `agy`, `start`, your own config's command, and `agent_start` over MCP). Reconnecting to a running agent is not a new start. Revoked, suspended, or expired (past grace) licenses refuse new agent starts (`LICENSE_REFUSED` — `REVOKED` / `EXPIRED`) and cannot download updates or the GUI, while `sync`, `stop`, `clean`, `status`, `results`, `read`, `inbox`, `serve`, `update`, `login`, and `ui` are never gated (and running agents continue undisturbed), so you always keep access to your work.

## Activate a computer

```bash
dockingbird license activate
```

The command asks for the key with the input hidden. Without a terminal it reads the key from standard input, so a clipboard works on a Mac.

```bash
pbpaste | dockingbird license activate
```

A key typed as an argument is refused with exit 2 before anything runs. That keeps it out of your shell history and out of `ps`. The refusal is `LICENSE_KEY_IN_ARGV`.

The step is done when the product prints this line, then the terms line and a count of linked computers.

```text
This computer is activated: {plan}, {seats:seat|seats}, {term}.
You use Dockingbird under its terms: {link}
  Computers linked: 4 of 30 (10 seats, 3 computers each)
```

Two options help a scripted install. `--label TEXT` names this computer in the list, and its default is the hostname. `--accept-terms VERSION` accepts that version of the agreement without a prompt. Activating again on a linked computer keeps its link.

## Read the status

```bash
dockingbird license status
```

This reads the license file on the computer and uses no network. It shows the state, the plan, the seats and any term end date. A Personal license has no end date. Then it shows how many computers one seat may link, this computer's label, the end of its lease and the last check-in.

```bash
dockingbird license status --refresh
```

With `--refresh` the command checks in with the license server first. Use it after you renew a license, after you free a seat from another computer, and after coming back online.

`dockingbird status` shows the license state in one line once the computer has a license file. With `--json`, status prints its values as fields a script can read.

## List the computers on a seat

```bash
dockingbird license activations
```

The command asks for the key, as `activate` does, and prints the count line and one line per linked computer. The list holds at most 80 computers, those seen longest ago first. When there are more, a line above it says how many it shows.

```text
{label}: activated {activated}, last seen {seen}, id {id}
Free a seat: dockingbird license activations --release ID
```

## Free a seat with --release

```bash
dockingbird license activations --release ID
```

The list above gives each computer an id. Pass the id of the computer you want to free. The product prints this line when it worked, then lists the computers that remain.

```text
The seat of activation {id} is free again.
```

Use this for a laptop that was lost or wiped. You can also release a linked computer from [Dockingbird Account](https://dockingbird.zeus.fyi/account/). A seat that nobody frees stops counting after 90 days.

## Move a seat to a new laptop

You change laptops, and the license already links three computers. The seat moves in four steps. The [cookbook](../../examples/move-your-seat/README.md) shows each one with its output.

1. On the old laptop, if you still have it, run `dockingbird license deactivate`. Skip this step when the old laptop is lost.
2. On the new laptop, install Dockingbird as the [install guide](../getting-started/install.md) describes.
3. Run `dockingbird license activate` on the new laptop. With the old link still held, it prints `LICENSE_SEATS_FULL` (`SEATS_FULL`) and names every linked computer with its id.
4. Free the old laptop with `dockingbird license activations --release ID` (or from [Dockingbird Account](https://dockingbird.zeus.fyi/account/)), then run `dockingbird license activate` again.

Run `dockingbird license status --refresh` on the new laptop to confirm. If the old laptop is still on, the same command there prints `This computer's seat was freed from another computer.` and the next step `dockingbird license activate`.

## Give a seat back

```bash
dockingbird license deactivate
```

This frees the seat this computer holds and removes its license file. It is done when the product prints this line.

```text
This computer no longer uses a seat of the license.
```

`dockingbird clean --all` gives the seat back first, then removes everything Dockingbird made. When the license server does not answer, `clean --all` still finishes and prints `LICENSE_SEAT_STILL_HELD`. Free that seat from another computer with `dockingbird license activations`. Run one of these two commands before you destroy a computer, a VM or a runner.

## Offline behavior and day counts

`dockingbird license status` needs no network, so it works anywhere. A command that asks the license server, such as `--refresh`, `activations` or `deactivate`, prints `LICENSE_AUTHORITY_UNAVAILABLE` when the server is out of reach. It exits 1 and changes nothing.

Without a check-in the license keeps working for its lease, so an offline computer or an outage at the license server interrupts nothing. When a new agent starts more than a day after the last check-in, Dockingbird checks in automatically (a failed check-in never stops a start while the lease holds). All linked computers check in to refresh their offline lease, including those on a Personal license. Renewal messages apply only to licenses with a fixed term.

| What status prints | What it means | What you run |
|---|---|---|
| `The license server hasn't answered lately; agents start while the lease lasts.` | The last check-in is old. The lease still holds and new starts warn (`LICENSE_NOTE`) and continue. | `dockingbird license status --refresh` |
| `It ends soon: renew it to keep starting new agents after that.` | The term ends within the warning window. New starts warn (`LICENSE_NOTE`) and continue. | Renew the license. |
| `The license ended; agents still start for a short grace time.` | The term ended and its grace period is running. New starts warn (`LICENSE_NOTE`) and continue until grace ends. | Renew, then `dockingbird license status --refresh` |
| `The license's term ended.` | The term and its grace period are over (`EXPIRED`). New agent starts are refused (`LICENSE_REFUSED`) and updates and GUI downloads stop, while running agents and `sync`, `stop`, `clean`, `status`, `results`, `read`, `inbox`, `serve`, `update`, `login`, and `ui` keep working. | Renew, then `dockingbird license status --refresh` |
| `{publisher} ended this license.` | The license was revoked or suspended (`REVOKED`). New agent starts are refused (`LICENSE_REFUSED`) and updates and GUI downloads stop, while running agents and ungated commands keep working. | `dockingbird license activate` with a current key |
| `The license server hasn't answered for too long.` | The offline gap passed the lease limit. New agent starts are refused (`LICENSE_REFUSED`) until this computer checks in. | Get online, then `dockingbird license status --refresh` |

Four figures are each the term the license names. They are the warning window, the length of a lease, the offline limit and the grace after a term ends. The status screen prints the lease end as `Lease until` and the last check-in as `Last check-in`. The one fixed figure on a customer page is 90 days for a seat nobody released.

## What each message means

A message id also arrives as `id` in `--json` output. The links lead to the catalogue entry with the full text.

| Message id | What it means | Exit |
|---|---|---|
| `LICENSE_REFUSED` | A new agent start was refused (no license, `EXPIRED` past grace, `REVOKED`/suspended, offline past lease, seat freed elsewhere, foreign/unreadable license file, or older Dockingbird). Running agents continue. | 1 |
| `LICENSE_NOTE` | A new agent started with a license warning (term ending soon, offline check-in overdue while lease holds, or expired in grace period). | 0 |
| `LICENSE_KEY_IN_ARGV` | The key was typed as an argument. Nothing ran. | 2 |
| `LICENSE_KEY_INVALID` | The license server does not know that key, or the text is not a key. | 1 |
| `LICENSE_SEATS_FULL` | Every computer the license admits is linked (`SEATS_FULL`). Free one via CLI or your account portal on `dockingbird.zeus.fyi`. | 1 |
| `LICENSE_UPDATE_NEEDS_LICENSE` | An index install updates only on an activated computer. | 1 |
| `LICENSE_AUTHORITY_UNAVAILABLE` | The license server was out of reach. Nothing changed. | 1 |
| `LICENSE_AUTHORITY_REFUSED` | The server refused for a reason with no wording of its own. | 1 |
| `LICENSE_PLATFORM_UNSUPPORTED` | The license program runs on Apple silicon Macs and arm64 Linux only. | 1 |
| `LICENSE_SEAT_STILL_HELD` | `clean --all` could not reach the server, so the seat is held. | 0 |
| `LICENSE_OPTION_INVALID` | A `--label`, `--accept-terms` or `--release` value has a character it does not take. | 2 |

Four more ids mean the license program is missing or damaged: `LICENSE_CLIENT_DAMAGED`, `LICENSE_CLIENT_UNAVAILABLE`, `LICENSE_CLIENT_DIGEST_MISMATCH` and `LICENSE_CLIENT_PATH_INVALID`. Each prints its next step. Run `dockingbird update` for the damaged and digest ids, `dockingbird license status` for the unavailable one, and unset the variable the message names for the path one.

## When it fails

| Message id | What it means and the fix |
|---|---|
| [LICENSE_REFUSED](../troubleshooting.md#license_refused) | New agent start refused (`NO_LICENSE`, `EXPIRED`, `REVOKED`, offline past lease, or freed seat). Follow the printed command (`activate`, `status --refresh`, or `update`). |
| [LICENSE_KEY_IN_ARGV](../troubleshooting.md#license_key_in_argv) | Paste the key when asked. |
| [LICENSE_KEY_INVALID](../troubleshooting.md#license_key_invalid) | Use your latest license-key email or [replace a lost key](#get-or-replace-your-license-key). |
| [LICENSE_SEATS_FULL](../troubleshooting.md#license_seats_full) | Free a computer with `--release ID` or from `dockingbird.zeus.fyi`. |
| [LICENSE_UPDATE_NEEDS_LICENSE](../troubleshooting.md#license_update_needs_license) | Activate, then update again. |
| [LICENSE_AUTHORITY_UNAVAILABLE](../troubleshooting.md#license_authority_unavailable) | Get online and run the command again. |
| [LICENSE_AUTHORITY_REFUSED](../troubleshooting.md#license_authority_refused) | Read the detail line the server returned. |
| [LICENSE_PLATFORM_UNSUPPORTED](../troubleshooting.md#license_platform_unsupported) | Use an Apple silicon Mac or arm64 Linux. |
| [LICENSE_SEAT_STILL_HELD](../troubleshooting.md#license_seat_still_held) | Free the seat from another computer. |
| [LICENSE_OPTION_INVALID](../troubleshooting.md#license_option_invalid) | Run `dockingbird license -h`. |
| [LICENSE_CLIENT_UNAVAILABLE](../troubleshooting.md#license_client_unavailable) | Run `dockingbird license status` to download the program again. |
| [LICENSE_CLIENT_DAMAGED](../troubleshooting.md#license_client_damaged) | Run `dockingbird update`. |

For the story of each refusal in the order a reader meets it, see [license refused](../troubleshooting/licence-refused.md). The idea behind seats is on the [licensing model](../concepts/licensing-model.md) page.
