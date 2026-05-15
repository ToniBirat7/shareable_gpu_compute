---
description: Run a code review on recent changes
---

Review the current uncommitted changes. For each changed file:

1. Read the diff with `git diff`
2. Check for: bugs, missing error handling, security issues, performance concerns, convention violations
3. Verify test coverage exists for the changes
4. Summarize findings grouped by severity: CRITICAL, WARNING, SUGGESTION
