---
description: Show project completion status and next steps
---

Analyze the current project state:

1. Run `git log --oneline -20` to see recent work
2. Check for any failing tests: `cd src/frontend && npm run test`
3. Check for lint errors: `cd src/frontend && npm run lint`
4. Review TODO/FIXME comments: `grep -rn "TODO\|FIXME\|HACK\|XXX" --include="*.ts" --include="*.tsx" --include="*.py" --include="*.js" --include="*.jsx" src/`
5. Compare implemented features against the "Current Status" section in CLAUDE.md
6. Report: what is working, what is broken, what is next
