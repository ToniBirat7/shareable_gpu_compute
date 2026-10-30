# AGENTS.md

Instructions for AI agents working in this repository.

**Everything lives in [`CLAUDE.md`](CLAUDE.md) and [`docs/README.md`](docs/README.md).**
This file is a pointer so tools looking for `AGENTS.md` find their way there, and nothing more.
It held a second copy of the project description until 2026-08-24, which drifted: it still
described a worker "vendoring llama.cpp", a design D1 rejected because llama.cpp cannot train.
Two files describing one project is how that happens, so there is only one now.

Before changing anything:

1. [`docs/DECISIONS.md`](docs/DECISIONS.md) is the authority. Thirty-nine decisions are locked
   there with what each rejected. If anything contradicts it, the other thing is stale.
2. [`docs/README.md`](docs/README.md) maps every document and says which to read for which
   question.
3. [`CLAUDE.md`](CLAUDE.md) has the rules and the commands used every session;
   [`docs/reference/COMMANDS.md`](docs/reference/COMMANDS.md) has every command,
   [`docs/reference/GOTCHAS.md`](docs/reference/GOTCHAS.md) every gotcha in full, and
   [`docs/reference/INCIDENTS.md`](docs/reference/INCIDENTS.md) has the dated ones and what is
   known to be stale.

Run the suite with `./scripts/ops/test.sh`. A bare `docker compose run` omits mounts the tests
need and reports a false green.
