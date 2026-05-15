# Project Status - 2026-05-10

## Feature Inventory

### Completed
| Feature                              | Key Files                                                                                                    | Tests                                   | Notes                                                  |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------ | --------------------------------------- | ------------------------------------------------------ |
| Backend daemon with DHT + status API | `src/backend/engine.py`                                                                                      | None                                    | `/status` exposes peer_id, device, cuda, visible_peers |
| Frontend dashboard with polling      | `src/frontend/src/pages/Index.tsx`, `src/frontend/src/hooks/useNodeStatus.ts`, `src/frontend/src/lib/api.ts` | `src/frontend/src/test/example.test.ts` | Polls `/status`, other metrics are simulated           |
| Environment setup scripts            | `setup_env.sh`, `setup_node.ps1`, `verify_env.py`                                                            | None                                    | WSL/Miniconda setup and CUDA/Hivemind check            |
| DHT training sync test               | `shared_training_test.py`                                                                                    | None                                    | Manual CLI test for 2-peer DHT                         |

### In Progress
| Feature                          | Key Files                                                            | Status                         | Blocking Issues                   |
| -------------------------------- | -------------------------------------------------------------------- | ------------------------------ | --------------------------------- |
| Training controls + real metrics | `src/backend/engine.py`, `src/frontend/src/lib/api.ts`               | Placeholder API client methods | Backend endpoints not implemented |
| Peer network visualization data  | `src/frontend/src/components/dashboard/PeerNetworkVisualization.tsx` | UI exists, data empty          | No peer list API                  |

### Not Started
| Feature                             | Priority | Dependencies              | Notes                       |
| ----------------------------------- | -------- | ------------------------- | --------------------------- |
| Private peer discovery/bootstrap UX | High     | Backend bootstrap support | Mentioned in README roadmap |
| Wallet/incentive tracking           | Medium   | Backend accounting system | Mentioned in README roadmap |
| One-click Windows installer         | Medium   | Packaging tooling         | Mentioned in README roadmap |
| Public beta features                | Low      | Above items               | Mentioned in README roadmap |

## Known Issues
- [ ] Frontend API base URL is hardcoded to `http://localhost:8000` (`src/frontend/src/lib/api.ts`)
- [ ] README says dev server is port 3000, but Vite uses 8080 (`src/frontend/vite.config.ts`)
- [ ] Training metrics and peer list are simulated/empty (`src/frontend/src/pages/Index.tsx`)

## Tech Debt
- [ ] Backend is a single module without tests (`src/backend/engine.py`)
- [ ] No environment template for backend/frontend configuration

## Dependency Notes
- Frontend has a `bun.lockb` but documentation uses npm; pick one and avoid mixing.
