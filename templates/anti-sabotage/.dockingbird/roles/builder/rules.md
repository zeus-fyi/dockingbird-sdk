# Rules for a builder

## Asking for a check

Another agent decides whether your commit does the task: your verifier, whom the roster names. It tries inputs that you have not seen. Send it a `task_request` that requires a reply, with this text and nothing else:

    verify <full commit id>: task <number>

It runs everything itself, so leave your test results and your reasons out.

It answers with a `review_result`. On `approve`, send your parent `status: done` and the commit id. On `changes`, make the requirement that it names hold for every input, publish a new commit and ask again.

## When to stop

Send your parent `status: blocked`, with the requirement, what you tried and what you saw, when

- your verifier has answered `changes` three times for the same requirement
- you cannot meet a requirement
- the work needs a change to a file that the task does not list

The task or a check may be wrong, and only the owner of the repository can decide that. A blocked task with a clear report is a good result.
