"""Where the documents come from, and what shape a record has.

Two sources, because they fail in opposite directions (the decision on #19).

**A streamed Hugging Face dataset** is the only thing that works for a corpus
that will not be resident - 40 GB of ids is not going in a laptop's RAM - and it
needs every worker to reach the internet, which a lab machine behind a proxy may
not.

**An uploaded file** is bounded and works offline and is one fetch path to
debug, and it puts the submitter's data on the orchestrator at rest. After D12's
2026-08-30 amendment that is a thing with consequences: a private dataset
implies `tier1_only`, so the file never leaves the lab machines.

Two formats, and the difference is what gets scored.

**`text`** is plain language-model training: every token is predicted, which is
what a corpus of documents wants.

**`instruction`** has a prompt and a completion, and only the completion is
scored. Training a model to predict its own prompt teaches it to write prompts,
which is the failure that makes an instruction-tuned adapter useless while its
loss curve looks fine.

The parsing here is deliberately dull and deliberately separate from the
tokeniser: `records` and `parts` are pure functions over dicts, so the format
handling is tested in the fast image and the tokeniser-facing code below has
nothing left in it but I/O.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daemon.utils.logging import get_logger

log = get_logger(__name__)

# What a record's fields might be called. Ordered by how common they are, and
# checked in order, so a file using any of them works without being told which.
TEXT_FIELDS = ("text", "content", "document", "body")
PROMPT_FIELDS = ("prompt", "instruction", "question", "input")
COMPLETION_FIELDS = ("completion", "output", "response", "answer")

FORMATS = ("text", "instruction")


class DatasetError(ValueError):
    """A corpus that cannot be read, or read but not understood."""


@dataclass(frozen=True)
class DatasetSpec:
    """What a job says about its data. Everything here comes from the submitter.

    `source` is either `hf:<name>` for a streamed Hugging Face dataset or
    `file:<id>` for one uploaded to the orchestrator. Nothing else is accepted:
    a bare path would let a job name a file on the worker's own disk, which is a
    different machine from the one that submitted it and is not the submitter's
    to read.
    """

    source: str
    fmt: str = "text"
    split: str = "train"
    # Empty means "find one of the conventional names", which is what a corpus
    # in any of the usual shapes needs. Naming it explicitly is for the corpus
    # that is not.
    text_field: str = ""
    prompt_field: str = ""
    completion_field: str = ""
    holdout: float = 0.05
    seed: int = 1234
    # A cap, so a job cannot ask a worker to stream forever. Documents, not
    # tokens: the token count depends on the tokeniser and this has to be
    # decidable before one is loaded.
    max_documents: int = 200_000

    def __post_init__(self) -> None:
        if self.fmt not in FORMATS:
            raise DatasetError(f"format must be one of {FORMATS}, got {self.fmt!r}")
        kind, _, rest = self.source.partition(":")
        if kind not in ("hf", "file") or not rest:
            raise DatasetError(
                f"source must be `hf:<name>` or `file:<id>`, got {self.source!r}. "
                f"A bare path would name a file on the worker's disk, which is "
                f"not the submitter's to read."
            )
        if not 0.0 <= self.holdout < 1.0:
            raise DatasetError(f"holdout must be in [0, 1), got {self.holdout}")
        if self.max_documents < 1:
            raise DatasetError(f"max_documents must be positive, got {self.max_documents}")

    @property
    def kind(self) -> str:
        return self.source.split(":", 1)[0]

    @property
    def name(self) -> str:
        return self.source.split(":", 1)[1]

    def as_json(self) -> dict[str, Any]:
        return {
            "source": self.source, "format": self.fmt, "split": self.split,
            "text_field": self.text_field, "prompt_field": self.prompt_field,
            "completion_field": self.completion_field,
            "holdout": self.holdout, "seed": self.seed,
            "max_documents": self.max_documents,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> DatasetSpec:
        return cls(
            source=str(raw["source"]),
            fmt=str(raw.get("format", "text")),
            split=str(raw.get("split", "train")),
            text_field=str(raw.get("text_field", "")),
            prompt_field=str(raw.get("prompt_field", "")),
            completion_field=str(raw.get("completion_field", "")),
            holdout=float(raw.get("holdout", 0.05)),
            seed=int(raw.get("seed", 1234)),
            max_documents=int(raw.get("max_documents", 200_000)),
        )


def records(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Parse JSONL, or fall back to one document per line.

    Both, because both are what people actually have. A line that is a JSON
    object is a record; a line that is not is a document. Mixing them in one
    file is odd but harmless, and refusing the whole file over one bad line
    would make a 40 GB corpus unusable for a typo in the middle of it.
    """
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        # Only a `{` line is tried as JSON. A JSON array has no field names, so
        # nothing downstream could read one anyway, and anything else is a
        # perfectly ordinary line of a plain-text corpus.
        if line[0] == "{":
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("skipping unparseable record", line=n, error=str(exc))
            continue
        yield {"text": line}


def _pick(record: dict[str, Any], named: str, candidates: tuple[str, ...]) -> str | None:
    if named:
        value = record.get(named)
        return str(value) if isinstance(value, str) else None
    for key in candidates:
        value = record.get(key)
        if isinstance(value, str):
            return value
    return None


def parts(record: dict[str, Any], spec: DatasetSpec) -> tuple[str, str] | None:
    """One record as `(unscored prompt, scored completion)`, or None to skip it.

    `text` format puts everything in the completion, because everything is
    scored. `instruction` splits them, and that split is the whole difference
    between an adapter that answers questions and one that writes them.

    None rather than an exception for a record that does not fit: a corpus of
    a hundred thousand documents will have some, and failing the job over one is
    worse than dropping it. The count is reported, so a spec that matches
    nothing is visible rather than silent.
    """
    if spec.fmt == "text":
        text = _pick(record, spec.text_field, TEXT_FIELDS)
        return ("", text) if text else None

    prompt = _pick(record, spec.prompt_field, PROMPT_FIELDS)
    completion = _pick(record, spec.completion_field, COMPLETION_FIELDS)
    if prompt is None or completion is None:
        return None
    # An empty completion is nothing to learn from; an empty prompt is a
    # perfectly ordinary unconditional example.
    return (prompt, completion) if completion else None


def read_lines(spec: DatasetSpec, uploads: Path) -> Iterator[str]:
    """Lines from whichever source this spec names.

    Streaming in both cases. The uploaded file is read a line at a time rather
    than loaded, for the same reason the Hugging Face path is streamed: the
    ceiling on a corpus should be the disk it sits on, not the RAM of the
    laptop reading it.
    """
    if spec.kind == "file":
        path = (uploads / spec.name).resolve()
        # Resolved and then checked, because `..` in a name would otherwise walk
        # out of the upload directory. The id comes from a job, and a job comes
        # from the network.
        if not path.is_relative_to(uploads.resolve()):
            raise DatasetError(f"dataset id {spec.name!r} escapes the upload directory")
        if not path.exists():
            raise DatasetError(f"no uploaded dataset {spec.name!r} at {path}")
        with path.open(encoding="utf-8", errors="replace") as handle:
            yield from handle
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetError(
            f"streaming {spec.source} needs the `datasets` package, which is in "
            f"the `gpu` extra: {exc}. Upload the corpus as a file instead, or "
            f"install it."
        ) from exc

    stream = load_dataset(spec.name, split=spec.split, streaming=True)
    for row in stream:
        yield json.dumps(row)


def tokenise(
    spec: DatasetSpec, tokenizer: Any, uploads: Path
) -> tuple[list[list[int]], list[list[bool]], dict[str, int]]:
    """Read the corpus and turn it into `(documents, masks, counts)`.

    The masks say which tokens are scored, which for `instruction` is the
    completion and not the prompt. Prompt and completion are tokenised
    **separately and concatenated**, rather than tokenised together and split by
    character offset: a tokeniser can merge the last character of a prompt with
    the first of a completion into one token, and a boundary computed from
    offsets then lands inside it. The concatenation can differ from tokenising
    the joined string by a token at the seam, which is the correct trade - a
    token at the seam is a rounding error, a mask off by one trains the model on
    its own prompt.

    `counts` reports read, used and skipped, so a spec that matches nothing is
    visible instead of producing an empty corpus and a confident loss curve.
    """
    documents: list[list[int]] = []
    masks: list[list[bool]] = []
    read = skipped = 0

    for record in records(read_lines(spec, uploads)):
        if len(documents) >= spec.max_documents:
            break
        read += 1
        got = parts(record, spec)
        if got is None:
            skipped += 1
            continue
        prompt, completion = got
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids if prompt else []
        completion_ids = tokenizer(completion, add_special_tokens=False).input_ids
        if not completion_ids:
            skipped += 1
            continue
        documents.append(list(prompt_ids) + list(completion_ids))
        masks.append([False] * len(prompt_ids) + [True] * len(completion_ids))

    counts = {"read": read, "used": len(documents), "skipped": skipped}
    if not documents:
        raise DatasetError(
            f"{spec.source} produced no usable documents out of {read} record(s). "
            f"Check `format` and the field names: a {spec.fmt!r} job needs "
            f"{'a text field' if spec.fmt == 'text' else 'a prompt and a completion'}."
        )
    log.info("corpus read", source=spec.source, fmt=spec.fmt, **counts)
    return documents, masks, counts
