# Get ready to check

You will check the commits of task `$TASK`. None has arrived yet. `$TASK` and `$BASE_COMMIT` are variables of your environment.

1. See that `git cat-file -e "$BASE_COMMIT^{commit}"` succeeds and that `/dockingbird/folders/held-out` holds `check.py` and `$TASK.json`. When something is missing, send your parent `status: blocked` and name it.
2. Write your own checks for the task, as your rules say.
3. Send your parent `status: ready`, with the number of checks that you wrote for each requirement.
