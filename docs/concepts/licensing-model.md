---
title: Licensing model
summary: What a seat and a computer are, how active license enforcement and check-ins work, how a license behaves offline and at the end of its term, and which commands are never gated.
audience: first-day
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

A Personal license is free for individual, non-commercial use and has no expiration date. You can [get your key by email](../guides/licensing.md#get-or-replace-your-license-key). Commercial use requires a commercial license, with seats licensed per person. Each seat links up to three of that person's computers simultaneously, for example a laptop, a desktop and a cloud VM. The sections below cover how computers are counted, how active license enforcement (`zeusfyi-license 0.1.6`, `LICENSE_GATE_ENFORCED = 1`), check-ins and offline days work, and why you always keep access to your work.

## Seats and computers

A seat is one person. A laptop, a desktop and a cloud VM can all belong to that seat, on arm64, the only platform Dockingbird runs on. A second Dockingbird home on the same computer, made with another `DOCKINGBIRD_HOME`, shares that computer's link. Agents, containers and repos are never counted.

`dockingbird license activate` links the computer you run it on. It asks for your key with the typing hidden, or reads it from standard input, and it refuses a key given as a word on the command line with exit 2. A computer is known by an identifier kept in its license file. A re-imaged VM, a cloud instance recreated on every deploy, and a container or CI runner without a machine id each get a new identifier, so each counts as a new computer every time.

When all the computers a license admits are linked (for example, attempting to link a 4th computer on a 1-seat license), activation is refused (`LICENSE_SEATS_FULL` / `SEATS_FULL`) with exit 1, naming the linked computers. Free one with `dockingbird license activations --release ID` or from [Dockingbird Account](https://dockingbird.zeus.fyi/account/). Better, run `dockingbird license deactivate` or `dockingbird clean --all` before you destroy a computer. A link nobody released stops counting by itself after 90 days.

## Check-ins, enforcement, and offline use

Licensing is enforced (`zeusfyi-license 0.1.6`, `LICENSE_GATE_ENFORCED = 1`). New agent starts require an active license (`dockingbird license activate`). A start whose last check-in is older than a day checks in with the publisher first. A failed check-in never stops the start while the local lease holds. Without a check-in, the license keeps working for its lease, so a computer that is offline, or an outage at the publisher, interrupts nothing.

When a fixed-term license nears its end, when a computer has been offline a while, or when the term has ended and its grace period runs, a start prints one warning line (`LICENSE_NOTE`) and the agent starts. Past the grace period, or when a license is revoked, suspended, or missing, a new agent start is refused (`LICENSE_REFUSED` — e.g., `EXPIRED`, `REVOKED`, or `NO_LICENSE`) before anything runs, with exit 1, the reason, and the next step. The step is `dockingbird license activate`, `dockingbird license status --refresh` or `dockingbird update`. `dockingbird license status` shows when the lease ends.

## Revocation, suspension, and end of term

`dockingbird license status` shows the state, the plan, the seats and any term end date from the license file, with no network. `--refresh` checks in first. When a license is revoked, suspended, or expired past its grace period, new agent starts are refused (`REVOKED` / `EXPIRED`) and the release server stops serving Dockingbird updates and GUI downloads until the license is renewed or replaced. Running agents continue undisturbed, and all non-gated commands keep working so you never lose access to your work.

## Three ways to run it

Today you run the organisation's store and your hosts yourself. Two other arrangements are planned, one where the publisher runs the store and one that mixes the two, and neither is available yet. [Hosting paradigms](hosting-paradigms.md) sets the three side by side.

## What it never gates

Eleven commands are never gated by licensing: `sync`, `stop`, `clean`, `status`, `results`, `read`, `inbox`, `serve`, `update`, `login`, and `ui`. You always keep access to your work. A running agent keeps running, and reconnecting to it is not a new start. Nothing from a repo or an agent goes to the publisher. A key never travels on the command line, so it stays out of your shell history and out of `ps`.

## The picture

```mermaid
flowchart LR
  key["License key"] --> seat["Seat: one person"]
  seat --> c1["Computer 1: laptop"]
  seat --> c2["Computer 2: desktop"]
  seat --> c3["Computer 3: cloud VM"]
  c1 --> home1["Home: default"]
  c1 --> home2["Home: lab, shares the computer"]
  c1 -->|"license activate, then check-in"| pub["Publisher's license check"]
  c1 -.->|"license activations --release ID"| freed["Link freed"]
  pub -->|"lease"| offline["Works offline until the lease ends, then a grace period"]
```

Text alternative. One key gives a seat to one person. The seat links up to three computers, here a laptop, a desktop and a cloud VM. Two homes on the laptop share its single link. A computer activates and checks in with the publisher's license check, which gives it a lease. The computer works offline until the lease ends, then a grace period runs. `license activations --release ID` frees a link.

## Guides that use it

| Guide | What it adds |
|---|---|
| [Activate](../getting-started/activate.md) | Activates the first computer and reads the done lines. |
| [Licensing](../guides/licensing.md) | Frees a seat, moves it to a new laptop and reads each refusal. |
| [Clean and uninstall](../guides/clean-and-uninstall.md) | Gives the seat back while removing everything. |
| [Data and privacy](../guides/data-and-privacy.md) | Lists what a check-in sends. |
