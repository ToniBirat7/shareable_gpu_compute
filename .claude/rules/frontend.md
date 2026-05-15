---
paths:
  - "src/frontend/src/components/**"
  - "src/frontend/src/pages/**"
  - "src/frontend/src/hooks/**"
  - "src/frontend/src/lib/**"
  - "src/frontend/src/**/*.tsx"
---

# Frontend Rules

## Component Patterns
- Dashboard components live in `src/frontend/src/components/dashboard` and are imported by pages.
- UI primitives live in `src/frontend/src/components/ui` (shadcn/ui).
- Global styles and utilities live in `src/frontend/src/index.css`.

## Styling Approach
- Tailwind CSS with design tokens defined in `src/frontend/tailwind.config.ts` and CSS variables in `src/frontend/src/index.css`.

## State Management
- React Query for server state (`useNodeStatus`).
- Local UI state via `useState` for simulated metrics.

## Routing
- React Router configured in `src/frontend/src/App.tsx`.
- Route components live in `src/frontend/src/pages`.

## Data Fetching
- API client in `src/frontend/src/lib/api.ts`.
- Polling hook in `src/frontend/src/hooks/useNodeStatus.ts`.

## UI Library
- shadcn/ui components in `src/frontend/src/components/ui`.
- Icons from `lucide-react`.
