"""Structured logging, and the audit channel that settlement writes to.

Until now the whole training path was silent. Across the orchestrator API, the
scheduler, the store and accounting there were zero `logger.` calls and one
`print()` - the swallowed dispatcher tick exception. A job that was rejected,
recovered or settled left no trace anywhere, so the only account of a run was
whatever the dashboard happened to be showing at the time, and the dashboard
shows current state rather than history. A job's row in the store is overwritten
on every transition, so the store does not remember either.

Two things follow from that, and they shape this module.

**Events carry fields, not sentences.** `job failed` with `job_id=...`
`reason=...` `restarts=2` can be filtered; "job 7a33 failed after 2 restarts:
peer closed the socket" can only be read. Call sites pass keywords:

    log = get_logger(__name__)
    log.info("job planned", job_id=job.job_id, stages=3, groups=1)

**Settlement gets its own channel.** `dscp.audit` carries the events a shared
department resource will eventually be asked to account for: what a job did,
when it stopped, and what each machine was paid for it. It is a separate logger
name rather than a level so that an operator can route or grep exactly those
lines without also getting every planning decision.

The file, when one is configured, is always JSON lines regardless of the console
format. A human reads the console; the file exists to be queried later, and a
format that needs parsing back out of aligned columns is not an audit trail.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
from pathlib import Path
from typing import IO, Any

# Where money and lifecycle events go. See the module docstring.
AUDIT = "dscp.audit"

# Attribute on the LogRecord that carries the structured fields. Anything is a
# valid choice as long as it cannot collide with a real LogRecord attribute,
# which is why it is not simply "fields".
_FIELDS = "dscp_fields"

# Keys the formatters emit themselves. A field of the same name would silently
# overwrite one of them, so it is renamed rather than dropped: an audit record
# that quietly lost its level is worse than one with an ugly key in it.
_CORE = frozenset({"ts", "level", "logger", "event", "exc"})

# Sized so a busy pool keeps roughly a week of lifecycle events. Nothing here is
# high volume - a step report is a debug line, and the audit channel writes once
# per job and once per credit entry.
_MAX_BYTES = 16 * 1024 * 1024
_BACKUPS = 5

_TEXT_FMT = "%(asctime)s %(levelname)-7s %(name)s  %(message)s"
_TEXT_DATE = "%Y-%m-%dT%H:%M:%S"


def _fields_of(record: logging.LogRecord) -> dict[str, Any]:
    got = getattr(record, _FIELDS, None)
    return got if isinstance(got, dict) else {}


def _token(value: Any) -> str:
    """One field value, readable on a console and unambiguous when it is not.

    A bare token stays bare; anything with whitespace in it is quoted, so
    `reason="peer closed the socket"` cannot be mistaken for three more fields.
    """
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    # Printable and without spaces stays bare. Anything else is quoted, which
    # also writes a control character as `\u001b` rather than handing a
    # terminal an escape sequence another machine chose (UI review, 2026-11-08).
    if text and text.isprintable() and not any(c.isspace() for c in text):
        return text
    return json.dumps(text, default=str)


class TextFormatter(logging.Formatter):
    """For a person watching a terminal."""

    def __init__(self) -> None:
        super().__init__(fmt=_TEXT_FMT, datefmt=_TEXT_DATE)

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        fields = _fields_of(record)
        if fields:
            line = line + "  " + " ".join(f"{k}={_token(v)}" for k, v in fields.items())
        return line


class JsonFormatter(logging.Formatter):
    """One object per line, for the file and for anything that ships logs."""

    def __init__(self) -> None:
        super().__init__(datefmt=_TEXT_DATE)

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": self.formatTime(record, _TEXT_DATE),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in _fields_of(record).items():
            out[f"{key}_" if key in _CORE else key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class EventLogger:
    """A logger whose methods take an event name and keyword fields.

    Thin on purpose. It holds a real `logging.Logger`, so levels, handlers and
    `logging.disable` all behave exactly as they always do, and a caller who
    needs something this does not expose can reach `.raw`.
    """

    __slots__ = ("raw",)

    def __init__(self, raw: logging.Logger) -> None:
        self.raw = raw

    # `event` is positional-only so that it is not also a name a caller is
    # forbidden to use as a field. `log.info("settled", event="step")` reads
    # perfectly well and would otherwise be a TypeError.
    def debug(self, event: str, /, **fields: Any) -> None:
        self._emit(logging.DEBUG, event, fields)

    def info(self, event: str, /, **fields: Any) -> None:
        self._emit(logging.INFO, event, fields)

    def warning(self, event: str, /, **fields: Any) -> None:
        self._emit(logging.WARNING, event, fields)

    def error(self, event: str, /, exc_info: bool = False, **fields: Any) -> None:
        self._emit(logging.ERROR, event, fields, exc_info=exc_info)

    def _emit(
        self, level: int, event: str, fields: dict[str, Any], exc_info: bool = False
    ) -> None:
        if not self.raw.isEnabledFor(level):
            # Cheap enough that a debug line per step costs nothing when debug
            # is off, which is what makes it safe to put one there.
            return
        # 3: past `_emit` and past the level method, so %(filename)s names the
        # code that actually logged rather than this file.
        self.raw.log(level, event, extra={_FIELDS: fields}, exc_info=exc_info, stacklevel=3)


def get_logger(name: str) -> EventLogger:
    return EventLogger(logging.getLogger(name))


def audit() -> EventLogger:
    """The settlement and lifecycle channel. See the module docstring."""
    return get_logger(AUDIT)


def configure(
    level: str = "INFO",
    fmt: str = "text",
    file: str | Path | None = None,
    stream: IO[str] | None = None,
) -> None:
    """Install handlers on the root logger. Idempotent.

    Configures the root rather than a `dscp` logger so that everything in the
    process - uvicorn included - is formatted the same way and lands in the same
    file. Replaces existing handlers, so calling this twice does not double
    every line, which a test that builds an app per case would otherwise do.
    """
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
        existing.close()

    console = logging.StreamHandler(stream)
    console.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    root.addHandler(console)

    if file is not None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        rotating = logging.handlers.RotatingFileHandler(
            path, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
        )
        rotating.setFormatter(JsonFormatter())
        root.addHandler(rotating)

    root.setLevel(level.upper())
