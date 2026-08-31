"""One lock for the orchestrator's mutable state, and the decorator that takes it.

`grep -rn "Lock()" daemon/` used to return exactly one hit, in `store/sqlite.py`.
`JobQueue`, `WorkerRegistry`, `JobProgress` and `PhiDetector` were plain mutable
objects, and two threads reach all of them: FastAPI runs `def` endpoints in an
anyio threadpool - every orchestrator route is `def` - and `Dispatcher._run`
mutates the same objects from a thread of its own.

Two of the races were concrete rather than theoretical. `_register_stages`
replaces `job.progress` wholesale while a concurrent `record_progress` is
folding events into the object it just replaced, so a report lands on a
`JobProgress` nothing will ever read again. And `job.settled` is checked and set
without atomicity, so a job that reaches a terminal state twice - which a
restart plus a late report does - can be metered and paid twice.

**One lock, not one per class.** The interesting operations span objects: the
dispatcher reads the registry, decides, and mutates a job; planning reads
liveness and writes a plan. Per-object locks would make each of those a sequence
of individually-consistent steps adding up to nothing, and would introduce a
lock order to get wrong. A single reentrant lock has neither problem, and the
critical sections are microseconds of dict work - the expensive things here are
the solver, which is milliseconds, and SQLite, which has its own lock beneath
this one and is never acquired in the other order.

Reentrant because these methods call each other: `plan()` calls `admit()` calls
`_reject()`, and every one of them is guarded.

The one thing this deliberately does not do is make a lock-free read safe. A
caller that reaches past these objects into a `Job` and iterates
`job.progress.stages` itself is unguarded, which is why `assignments_for_plan`
and the API's `_job_json` take the lock too.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any, TypeVar, cast

# Held by `WorkerRegistry`, the `JobQueue` built on it, and the `Dispatcher`
# built on that. Created per registry rather than at module level so a test can
# build an independent orchestrator without sharing a lock with every other one.
_F = TypeVar("_F", bound=Callable[..., Any])


def new_lock() -> threading.RLock:
    return threading.RLock()


def guarded(fn: _F) -> _F:
    """Run this method holding `self.lock`.

    A decorator rather than `with self.lock:` in thirty method bodies: the
    failure mode of both is forgetting one, and this way forgetting is visible
    as a missing line above the `def` rather than invisible inside it.
    """

    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self.lock:
            return fn(self, *args, **kwargs)

    return cast(_F, wrapper)
