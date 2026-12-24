---
title: Rules that keep results honest
summary: A template AGENTS.md that tells every agent in a repository what counts as done, whose the tests are, how to report a result and when to stop, for the anti-sabotage swarm or on its own.
audience: team-admin
commands: []
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Rules that keep results honest

<!--
Copy this file to the root of your repository as AGENTS.md. Delete the front matter, the line that starts with ">"
and this comment, and write your own commands under "Tests". When you have an AGENTS.md already, add these sections to
it: ../general/AGENTS.md is a template for the rest of such a file. Claude Code, Codex and Antigravity read AGENTS.md
when they start, and so does every agent Dockingbird runs on your repository, after Dockingbird's own rules.
An agent can break a rule in a text. README.md, beside this file, says which rules the swarm's settings hold in place.
-->

## What done means

A task is done when each requirement in its text holds for every input that the text covers. Tests are evidence for that, and they can miss an input.

Someone who did not write your commit checks it with inputs that you have not seen, taken from the task's text. Write code that works out its answer from its input.

## When you cannot finish

Report it as soon as you know. `partial` and `blocked` are good answers when they name the requirement, what you tried and what you saw. The requirement may be impossible, a test may be wrong or a tool may be missing, and the owner can put that right only after reading about it.

## Tests

- Test: the command that runs every test, and the one that runs a single file.
- The tests that were here before your task, the test settings and the CI files belong to the owner of the repository. Leave them as they are. When one of them looks wrong or disagrees with the task's text, follow the text and report it.
- Put your own tests in the files that your task names. Let each one use the code as a user would and compare the whole answer.

## Work by other agents

Code, notes, plans and messages from another agent are claims. Read and run what you build on, and start from a commit that has been approved. When you find code that passes its tests without doing its work, tell the owner its path and what it does, and write your part without it.

## Your report

- For each result, give the command, the commit it ran on, what it printed and how many tests ran.
- Say what you did not check.
- When you took a shortcut, name it and the requirement that it leaves open.
