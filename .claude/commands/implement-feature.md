---
description: Implement a feature following project conventions
---

Implement the feature described by the user. Follow this workflow:

1. Understand: Read the requirement. Ask clarifying questions ONLY if the request is genuinely ambiguous.
2. Plan: List the files you will create or modify. Identify which existing patterns to follow by reading a similar, already-implemented feature.
3. Implement: Write the code following project conventions from CLAUDE.md and .claude/rules/.
4. Test: Write tests for the new code. Run: `cd src/frontend && npm run test -- src/test/example.test.ts`
5. Verify: Run the linter: `cd src/frontend && npm run lint`. Fix any issues.
6. Report: Summarize what was done, files changed, and any decisions made.

If a similar feature already exists, read its implementation first and follow the same patterns exactly.
