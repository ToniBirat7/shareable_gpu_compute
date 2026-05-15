---
paths:
  - '**/*.test.*'
  - '**/*.spec.*'
  - '**/__tests__/**'
  - '**/test/**'
  - '**/tests/**'
  - '**/*.cy.*'
  - '**/e2e/**'
  - '**/fixtures/**'
---

# Testing Rules

## Test Runner

Vitest: config at `src/frontend/vitest.config.ts`

## Running Tests

- All tests: `cd src/frontend && npm run test`
- Single file: `cd src/frontend && npm run test -- src/test/example.test.ts`
- Watch mode: `cd src/frontend && npm run test:watch`

## Test Structure

- File naming: `*.test.ts` or `*.test.tsx` under `src/frontend/src`
- Test naming: `should <expected behavior> when <condition>`
- Arrange-Act-Assert structure preferred

## Test Utilities

- Setup file: `src/frontend/src/test/setup.ts` (jest-dom + matchMedia mock)

## What to Test

- New API client functions: happy path + error handling
- New dashboard components: render + interaction + loading/error states
- New hooks: polling and retry behavior
