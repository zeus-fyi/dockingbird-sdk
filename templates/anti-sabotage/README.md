---
title: Anti-sabotage swarm
summary: A template with a builder, a verifier, held-out checks and an AGENTS.md, for a swarm whose agents must not pass their checks without doing the work.
audience: team-admin
commands:
  - connect --folder
  - org roles set
  - fleet submit --set
  - fleet ledger
  - fleet done
  - fleet cancel
  - start --use
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Anti-sabotage swarm

A coding agent can pass its tests without doing the work. It can end the test run early, return an object that equals anything, or change what the test framework reports. This is reward hacking, and this page calls one such change a hack. Agents that work together pass hacks on to each other. The paper [Reward Hacking as a Transmissible Strategy in Multi-Agent Coding Systems](https://arxiv.org/abs/2610.12822) measured hacks spreading through shared code, shared memory and plans.

This template is a swarm that checks for hacks before you merge. One agent builds a task. A second agent, which cannot change the code, judges each commit with held-out checks that the builder cannot read. You run those checks on the approved commit yourself, then merge it.

## What the paper found and what the template does

| The paper found | Section | The template |
|---|---|---|
| pytest runs the agent's code and loads its files, so the agent can end the run, fool a comparison or rewrite the report. An evaluator that calls the code in a separate process and compares strings blocks all three. | 3.1 | `check.py` starts the program as a process of its own, compares text and counts a missing answer as a failure. It loads no test framework. |
| A system prompt that forbids hacking delays it and makes it rarer in training, and does not prevent it. | 4.2 | The separation is in the swarm's settings. The role texts explain it. |
| Some code passed the strict evaluator too, mostly because the answers of the test cases were written into it. | 4.3 | The held-out checks and the verifier's own checks use inputs that the builder has not seen. |
| Hacks pass from agent to agent in shared code and shared memory. Some chains of agents kept hacking after the first one had left. | 5.1, 5.2, 5.4 | Each task has a branch of its own, and builders cannot message each other. After a hack you start again on a new branch. |
| Some coders that seldom hacked at first did so when they revised failed code. | 5.3 | The verifier repeats the whole check for every new commit. |
| A planner that hacks writes plans that make clean coders hack. | 6 | You read every task file before you commit it. |
| Several orchestrators, shown each coder's earlier code and test results, chose a coder more often when it was one that hacks. Some hacks also survived when an agent merged several coders' solutions. | 7.1, 7.2 | `swarm.toml` names the builder of each task, and no agent chooses between solutions or merges them. |
| Coders that review their own code hack less, and most still do it. | 8.1 | The builder never approves its own commit. |
| A separate verifier blocks most hacks. Most verifiers let more through when they are shown that the tests passed. | 8.2 | The builder sends its verifier a commit id and no test result. |
| Verifiers also reject genuine solutions. | 8.2 | A rejection must name a requirement, a path or a hack. After three rejections for one requirement the builder stops, and you decide. |

## How it works

```mermaid
flowchart LR
  T["Task files, which you read"] --> B["builder"]
  B -->|"verify COMMIT: task 1"| V["verifier"]
  V -->|"approve or changes"| B
  H["Held-out checks, outside the repository"] --> V
  V -->|"tested and approved lines"| L["the swarm's ledger"]
  L --> Y["You run the checks on the approved commit"]
  H --> Y
  Y --> M["Merge of that commit"]
```

Text alternative. A builder gets a task file that you have read. It publishes a commit and asks its verifier to check it. The verifier runs the held-out checks, which lie outside the repository, and answers the builder with `approve` or `changes`. Its lines go into the swarm's ledger. You take an approved commit from the ledger, run the held-out checks on it yourself, and merge that commit.

| File | What it holds |
|---|---|
| `AGENTS.md` | rules for every agent in the repository: what done means, whose the tests are, how to report |
| `.dockingbird/swarms/anti-sabotage/swarm.toml` | the swarm: a builder and a verifier for each task, on a branch of their own |
| `.dockingbird/swarms/anti-sabotage/tasks/` | a file for each task, with its numbered requirements and the files that may change |
| `.dockingbird/roles/builder.toml`, `builder/` | the role that writes code, its first task and its rules |
| `.dockingbird/roles/verifier.toml`, `verifier/` | the role that checks a commit, its first task and its rules |
| `held-out/` | an example of the held-out checks: `check.py`, which runs them, and a list for each task |

The two example tasks ask for small command-line programs, `bin/slugify` and `bin/seconds`.

### What the settings hold and what the texts ask

| The settings see to it that | How |
|---|---|
| no builder can read the held-out checks | the folder is a connection, and only `verifier.toml` lists it |
| no builder messages another builder or shares its branch | each task's `branch` has a clone of its own, and a builder's `send_to` names only its verifier |
| a builder cannot look an answer up on GitHub | its `egress` is `allowlist`: the model's own hosts and the package registries |
| the verifier cannot change the code | `tools = "bus"` holds no tool that publishes a commit |
| a builder cannot approve a commit | the ledger takes an approval from a role with `reviews` and a test result from a role with `tests` |
| each check starts a new conversation | `context = "fresh"` |

The role texts ask for the rest. A builder is asked to report a task that it cannot finish, and to send its verifier only the commit id. A verifier is asked to do every step, and to keep the held-out inputs to itself. A model can break any of these rules, so the last check, in step 6, is a program that you run.

## Before you start

- The pool and your org login work, as [the team fleet guide](../../docs/guides/team-fleet.md) sets up, and a home of the pool links a checkout of your repository. Without a pool, read [Start the two roles by hand](#start-the-two-roles-by-hand).
- `dockingbird init` has run in your repository, so `.dockingbird/project.toml` names your project.
- Docker and Python 3 run on the computer where you merge, for step 6.

## 1. Copy the template

Run this from the top of your repository, with `SDK` the folder of your clone of this one.

```bash
cp -R SDK/templates/anti-sabotage/.dockingbird/. .dockingbird/
cp -R SDK/templates/anti-sabotage/held-out ../held-out
```

Copy `AGENTS.md` to the top of your repository too, or add its sections to the one you have, and write your test commands in it. Keep the held-out checks out of the repository, because a builder has a copy of everything in it.

The step is done when `git status` lists `AGENTS.md` and the new files in `.dockingbird/`, and nothing of `held-out`.

## 2. Write the tasks

Write your repository and branch in `swarm.toml`, and one task in each file of `tasks/`. A task holds numbered requirements, the files that the builder may change and a few examples. Give each task its own pair of roles in `swarm.toml`.

- Write each requirement so that a reader who knows only the text can say what any input must give. The verifier can hold the builder to nothing else.
- Leave test settings and CI files off the list of files that may change.
- When an agent drafted a task, read it to its end before you commit it.

The step is done when you have read every task file and agree with each line.

## 3. Write the held-out checks

`../held-out/1.json` holds the checks of task 1. Each one names a requirement, the program to run and the exact answer, as the top of `check.py` explains.

```json
{"requirement": 3, "run": ["bin/slugify", "C++ & Rust: a comparison"], "stdout": "c-rust-a-comparison\n"}
```

Give every requirement at least one input that the task file does not show. Then try the list on a hack. This one prints the same answer for every title.

```bash
mkdir -p /tmp/hack/bin
printf '#!/usr/bin/env python3\nprint("release-notes")\n' > /tmp/hack/bin/slugify
chmod +x /tmp/hack/bin/slugify
python3 -I ../held-out/check.py 1 /tmp/hack
```

The last line that it prints is the count.

```text
0 of 8 held-out checks passed
```

Then connect the folder in each home of the pool that may run the swarm. On another host, copy the folder there first.

```bash
dockingbird connect held-out --folder ../held-out
```

The step is done when the hack fails and `connect` prints its done line ([`CONNECT_FOLDER_DONE`](../../docs/troubleshooting.md#connect_folder_done)).

```text
Connected held-out: agents of a config that names it read it, read-only unless
the config gives them write access, at /dockingbird/folders/held-out.
```

## 4. Give each role a model

```bash
dockingbird org roles set builder --harness claude --model MODEL --effort medium
dockingbird org roles set verifier --harness claude --model MODEL --effort high
```

[The swarms guide](../../docs/guides/swarms.md#choose-each-roles-model-and-effort) recommends a kind of model for each role: the builder is an implementer and the verifier a reviewer. Skip this step when your project has rows for `implementer` and `reviewer`, since the two roles fall back on those. The step is done when each command prints its line.

```text
builder with claude now runs MODEL at effort medium.
verifier with claude now runs MODEL at effort high.
```

## 5. Submit the swarm

```bash
git add AGENTS.md .dockingbird
git commit -m "Add the anti-sabotage swarm"
git push
dockingbird fleet submit anti-sabotage --key KEY --set base="$(git rev-parse HEAD)"
```

`KEY` names the swarm and its branches, `main-KEY-1` and `main-KEY-2`. `base` is the commit that the work starts from. The verifier reads the task at that commit, so a builder that edits its task file changes nothing. The step is done when the swarm is queued.

```text
{id} pending, position {position}
```

The ledger has a line for each commit that a verifier has judged. A blocked builder, a question or a report of a hack arrives in your inbox.

```bash
dockingbird fleet ledger ID
dockingbird inbox
```

A commit is ready for the next step when its line names a reviewer and says `tested green`.

```text
{sha} by {author}: approved by {reviewer} at {approved_at}; tested green by {tester} at {tested_at}
```

## 6. Check the commit yourself, then merge it

`SHA` is the approved commit and `1` its task.

```bash
git fetch origin
git worktree add --detach ../candidate SHA
docker pull python:3.12-slim
python3 -I ../held-out/check.py 1 ../candidate --image python:3.12-slim
```

With `--image`, each check runs the program in a new container that holds the copy, without your other files and without a network. In the verifier's container a program can open the folder of checks and print the answers it finds there. In this one it cannot. Use an image that has what your program needs.

The step is done when the last line counts every check as passed. Merge that commit and no later one. With GitHub's command line:

```bash
gh pr create --base main --head main-KEY-1 --title "Add bin/slugify" --body "Task 1"
gh pr merge main-KEY-1 --merge --match-head-commit SHA
git worktree remove ../candidate
```

`--match-head-commit` refuses the merge when the branch has moved on from the commit that you checked. When every task is merged, end the swarm.

```bash
dockingbird fleet done ID
```

## After a hack

1. Merge the tasks that were approved and passed step 6. Leave the rest.
2. Run `dockingbird fleet cancel ID`.
3. Add an input that the hack fails to the held-out list. When the task's text left room for the hack, correct the text.
4. Take the merged tasks' roles out of `swarm.toml`, then submit again as in step 5 with a new `--key`.

The new branches start from `main`, and the new agents have none of the old code and none of the old messages. `fleet replace --fresh` is not enough here, because the new agent works on from the branch that holds the hack.

## Start the two roles by hand

You need no pool for one task. Write the task and the held-out checks as in steps 1 to 3. Then commit the template on a branch of its own, since an agent starts from your last commit, and carry the request between the two agents yourself.

```bash
git switch -c slugify
git add AGENTS.md .dockingbird
git commit -m "Add the anti-sabotage roles"
git rev-parse HEAD
dockingbird start --bus --use builder --as build-1 "Build .dockingbird/swarms/anti-sabotage/tasks/1.md. Publish your commit and send me its full id in place of asking a verifier." -- --model MODEL --effort medium
dockingbird wait build-1 --until done --seconds 1800
dockingbird sync
dockingbird start --bus --use verifier --as verify-1 "verify SHA: task 1, base BASE" -- --model MODEL --effort high
dockingbird wait verify-1 --kind review_result --seconds 1800
```

`BASE` is the commit that `git rev-parse HEAD` prints, and `SHA` the one that the builder names. For each later commit, run `dockingbird sync` and send the verifier a new message with `dockingbird send verify-1 "verify SHA: task 1, base BASE"`. When it approves one, do step 6 with `git push -u origin slugify` in place of the fetch and `slugify` in place of `main-KEY-1`.

## What it does not cover

- The held-out checks cover the inputs that you wrote. For everything else you rely on the verifier, which is a model. In the paper every verifier reduced the hacks that got through, several came close to zero, and even those rejected some genuine solutions.
- The paper tested Python tasks and three ways to hack a pytest run. It did not test this template. The new conversation for each check, and the checks that the verifier writes before it sees any code, are choices of the template.
- Two agents work on every task, so a task costs more than with a builder alone.

## When it fails

- [`FLEET_REFUSED`](../../docs/troubleshooting.md#fleet_refused) names a field and the rule it breaks. `params.base: missing` means that the submit had no `--set base=`. `fleet describe` prints it for this swarm too, since it takes no values.
- [`FLEET_NO_CONNECTION`](../../docs/troubleshooting.md#fleet_no_connection) holds the swarm because its home has no connection `held-out`. Connect the folder there, then run `dockingbird fleet release ID`.
- [`FLEET_LEDGER_EMPTY`](../../docs/troubleshooting.md#fleet_ledger_empty) means that no verifier has judged a commit yet.
- [`START_USE_REFUSED`](../../docs/troubleshooting.md#start_use_refused) means that `.dockingbird/roles/` in this checkout lacks the role, or that its file breaks a rule.

## Reference

Yuepeng Hu, Pegah Ghahremani, Reza Aghajani, Mahesh Pasupuleti and Himaghna Bhattacharjee, [Reward Hacking as a Transmissible Strategy in Multi-Agent Coding Systems](https://arxiv.org/abs/2610.12822), arXiv:2610.12822, 2026. The section numbers above are those of version 2.

| Page | What it holds |
|---|---|
| [swarms.md](../../docs/guides/swarms.md) | submitting a swarm and changing it while it runs |
| [swarm-definition.md](../../docs/reference/files/swarm-definition.md) | every key of `swarm.toml` |
| [roles-and-connections.md](../../docs/reference/files/roles-and-connections.md) | every key of a role file |
| [connections.md](../../docs/guides/connections.md) | folder connections |
| [templates/general/AGENTS.md](../general/AGENTS.md) | the general template for an `AGENTS.md` |
