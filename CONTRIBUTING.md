# Contributing to DSCP

## Read this first

`docs/README.md` indexes every document and says which to read for which question.
`docs/DECISIONS.md` is the authority: thirty-nine locked decisions, each with what it rejected and
why.
If anything else contradicts it, the other thing is stale.

`docs/RESUME.md` says where the last session stopped and what is open.

## The one rule that matters

**Run it, do not only test it.**
Every serious bug in this project was found by running it, and none of them by the suite:
a phi detector that returned zero suspicion so a dead worker stayed dispatchable forever,
a progress batcher using a receive deadline as a send deadline,
a planner that counted weights and called it memory and came out 42% under.
The suite is large and it passed through all of them.

A change to planning, memory or the wire needs a number from a real run, not a description of
what should happen.

## Setting up

    uv sync                                   # never pip
    ./scripts/ops/verify.sh                   # everything: lint, types, both test images, cargo, tsc
    .venv/bin/python -m pytest tests/ -q      # the Python suite alone, no GPU needed

With Docker, `./scripts/ops/test.sh` wraps the compose run with every mount the suite needs.
**Always mount `daemon/` and `tests/`**: the Dockerfile bakes source at build time, so an
unmounted run silently tests the last-built image and reports a false green.

Lint and types:

    .venv/bin/python -m ruff check daemon/ tests/ scripts/
    .venv/bin/python -m mypy daemon/

Rust supervisor:

    cd worker && cargo build --release --target x86_64-unknown-linux-gnu
    cargo test --release --target x86_64-unknown-linux-gnu

`.cargo/config.toml` may redirect the target directory; ask `cargo metadata` rather than guessing.

## Running it without a GPU

Neither the orchestrator nor the dashboard needs one:

    uv run scripts/ops/orchestrator.py --port 8000     # 127.0.0.1 by default, on purpose
    cd dashboard && npm run dev

Bind `--host 0.0.0.0` only when real workers must reach it.
A checkout run has authentication off when enrolment_secret and operator_token are empty in daemon/config.py, and a campus network is not the place to discover that by accident.

## Style

- No em dash anywhere. A plain dash instead.
- One sentence per line in long markdown, so diffs are readable.
- Comments explain *why*, and especially why an obvious alternative is wrong. A comment that
  restates the code earns nothing.
- Match the surrounding code. Do not reformat what you did not change.
- No agent co-author lines in commits.

## Commit messages

Say what changed and what it fixes, then the evidence.
The subject line is a sentence, not a label.
If a bug was found by running rather than testing, say so: that is the most useful thing a future
reader learns from it.

## Tests

Name the behaviour, not the function:
`test_two_peers_that_cannot_reach_each_other_are_never_put_side_by_side`, not `test_ordering`.

Where a test can use a number a spike measured, use it.
A regression then shows up as a contradiction with reality rather than with an invented constant.

When a change makes an existing scenario impossible, resize the scenario rather than weakening
the assertion.
A test that no longer pins anything is worse than no test.

## What needs a decision first

Anything that contradicts `docs/DECISIONS.md`.
Several decisions have already been revised by measurement, so the answer is often yes, change it,
but the decision moves in the same commit.
