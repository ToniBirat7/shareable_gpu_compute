---
name: codebase-navigator
description: Use when you need to understand how a feature is implemented or find where specific logic lives. Triggers on questions like "where is X handled", "how does Y work", "find the code that does Z".
---

# Codebase Navigator

When asked to find or understand existing code:

1. Start with the relevant entry point from this map:
   - API routes: `src/backend/engine.py`
   - Components: `src/frontend/src/components`
   - Business logic: `src/backend/engine.py`
   - Data models: none (no database layer yet)
   - Utilities: `src/frontend/src/lib/utils.ts`
   - Config: `src/frontend/*.config.*`

2. Use grep/find to locate the specific code. Examples:
   - `grep -rn "peer_id" --include="*.py" src/backend`
   - `find src/frontend/src -name "*Status*" -type f`

3. Trace the full chain: entry point -> handler -> service -> data layer

4. Report your findings with file paths and line numbers so the user can verify.

Never guess. Always read the actual code.
