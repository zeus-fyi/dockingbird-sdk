#!/usr/bin/env python3
"""Run one task's held-out checks on a copy of the repository.

    python3 -I check.py TASK COPY [--image IMAGE]

TASK names the list of checks beside this script: 1 reads 1.json. COPY is a checkout of the commit to judge.

Each check starts the program as a process of its own, in COPY, and compares what it printed and its exit status with
the answer in the list. Only an exact match passes, so a program that stops early, hangs or prints nothing fails. No
test framework is loaded, so no file of COPY can change how a result is counted.

With --image, each check runs in a new container of that image. The container holds COPY, read-only, and no network,
so the program can read neither these checks nor your other files. Use it for the run that decides a merge.

A list holds one object for each check:

    requirement  the number of the requirement in the task file
    run          the program and its arguments, such as ["bin/slugify", "Hello"], or for a library
                 ["python3", "-c", "import slugs; print(slugs.slugify('Hello'))"]
    stdin        the text it reads; left out, it reads nothing
    stdout       the exact text it must print on standard output
    stderr       the exact text it must print on standard error; left out, any
    exit         its exit status; left out, 0

It prints a line for each check, with the requirement and never the input, then the count. It ends 0 when every check
passed, 1 when one failed and 2 when the checks could not run. A run that prints no count did not finish, whatever its
exit status.
"""
import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

CHECK_SECONDS = 30  # the longest one check may take


def cannot_run(reason):
    print(f"The checks could not run: {reason}", file=sys.stderr)
    sys.exit(2)


def run(words, check, copy):
    """The finished run of these words in the copy, or None when it could not start or gave no answer in time."""
    try:
        return subprocess.run(words, cwd=copy, input=check.get("stdin", "").encode(), capture_output=True,
                              timeout=CHECK_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_in_container(check, copy, image):
    """The same for a check's program in a new container that holds the copy and nothing else of this computer.

    docker makes the container first and starts it apart, so that its own warnings stay out of the program's output.
    """
    name = f"held-out-{uuid.uuid4()}"
    try:
        made = subprocess.run(["docker", "create", "--rm", "--interactive", "--name", name, "--network", "none",
                               "--read-only", "--tmpfs", "/tmp", "--mount",
                               f"type=bind,source={copy},target=/copy,readonly", "--workdir", "/copy",
                               image, *check["run"]], capture_output=True)
    except OSError as error:
        cannot_run(error)
    if made.returncode != 0:
        cannot_run(made.stderr.decode(errors="replace").strip())
    ran = run(["docker", "start", "--attach", "--interactive", name], check, copy)
    if ran is None:
        subprocess.run(["docker", "kill", name], capture_output=True)
    return ran


def holds(check, ran):
    """Whether the program gave exactly the answer that the check expects."""
    return (ran is not None
            and ran.returncode == check.get("exit", 0)
            and ran.stdout == check["stdout"].encode()
            and ("stderr" not in check or ran.stderr == check["stderr"].encode()))


def main():
    parser = argparse.ArgumentParser(description="Run one task's held-out checks on a copy of the repository.")
    parser.add_argument("task")
    parser.add_argument("copy", type=Path)
    parser.add_argument("--image")
    asked = parser.parse_args()
    copy = asked.copy.resolve()
    if not copy.is_dir():
        cannot_run(f"no folder {copy}")
    try:
        checks = json.loads((Path(__file__).resolve().parent / f"{asked.task}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        cannot_run(error)
    if not checks:
        cannot_run(f"the list of task {asked.task} is empty")
    passed = 0
    for check in checks:
        ran = run_in_container(check, copy, asked.image) if asked.image else run(check["run"], check, copy)
        good = holds(check, ran)
        passed += good
        print(f"requirement {check['requirement']}: {'pass' if good else 'fail'}")
    print(f"{passed} of {len(checks)} held-out checks passed")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
