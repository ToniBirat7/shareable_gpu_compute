---
paths:
  - "src/**"
---

# Architecture Rules

## Data Flow
Backend: `python src/backend/engine.py` -> FastAPI app -> `/status` -> DHT state -> JSON response
Frontend: `Index.tsx` -> `useNodeStatus` -> `fetchNodeStatus` -> `GET http://localhost:8000/status` -> React Query cache -> UI

## Module Boundaries
- Frontend pages import components and hooks; components should not import pages.
- All frontend API calls stay in `src/frontend/src/lib/api.ts`; hooks wrap them in `src/frontend/src/hooks`.
- Backend DHT state is managed through `GlobalState` in `src/backend/engine.py`.

## Dependency Direction
Frontend: `pages` -> `components` -> `components/ui` and `lib`
Frontend hooks depend on `lib`, not the other way around.
Backend handlers depend on DHT state, never the reverse.

## Adding New Features Checklist
1. Add or extend backend endpoint in `src/backend/engine.py`.
2. Add API client function in `src/frontend/src/lib/api.ts`.
3. Add a hook in `src/frontend/src/hooks` if polling or caching is needed.
4. Update or add UI in `src/frontend/src/pages` and `src/frontend/src/components`.
5. Add/extend frontend tests in `src/frontend/src/test`.
