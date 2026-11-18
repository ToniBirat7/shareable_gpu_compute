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
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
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
# A Hub repository id: `owner/name`, each part starting with a letter or digit.
HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", re.ASCII)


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
    # The Hugging Face config (the hub calls it a subset). Nearly every corpus
    # worth pre-training on has one - `fineweb-edu` publishes `sample-10BT`
    # alongside 96 monthly crawls - and `load_dataset` refuses a multi-config
    # dataset without being told which. Without this the `hf:` path reaches only
    # the single-config datasets, which is not where a pre-training corpus is.
    config: str = ""
    # A commit on the hub. Three groups each build the corpus independently and
    # every one of them must get the same windows in the same order, because a
    # stage is handed a *span of positions* in a global order derived from the
    # window count. A dataset that gains a shard between two of those builds
    # gives them different counts, and the spans then overlap and leave gaps -
    # which is the failure the Feistel order was introduced to remove, arriving
    # by the other door. Empty means whatever the hub serves today, which is
    # fine for one machine and not for three.
    revision: str = ""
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
        if kind == "hf" and (not HUB_ID.fullmatch(rest) or ".." in rest):
            # `load_dataset` reads a name that is a folder as a local dataset,
            # and a bare builder name (`json`, `text`) globs the working
            # folder: anything but `owner/name` can be the worker's own files.
            raise DatasetError(
                f"source {self.source!r} is not a Hugging Face id: `hf:` takes "
                f"`owner/name`, and anything else can name a folder on the worker"
            )
        if kind == "file" and (self.config or self.revision):
            raise DatasetError(
                f"config and revision name a Hugging Face dataset; {self.source!r} "
                f"is an uploaded file, and setting them there would silently do "
                f"nothing"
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
            "config": self.config, "revision": self.revision,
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
            config=str(raw.get("config", "")),
            revision=str(raw.get("revision", "")),
            text_field=str(raw.get("text_field", "")),
            prompt_field=str(raw.get("prompt_field", "")),
            completion_field=str(raw.get("completion_field", "")),
            holdout=float(raw.get("holdout", 0.05)),
            seed=int(raw.get("seed", 1234)),
            max_documents=int(raw.get("max_documents", 200_000)),
        )


# How long a worker waits for the Hub to name a dataset's commit before it
# builds or reads its corpus as it would have unpinned.
HUB_HEAD_TIMEOUT_S = 20.0


def hub_head(name: str) -> str:
    """The commit the Hub serves for dataset `name` now."""
    from huggingface_hub import HfApi

    return str(HfApi().dataset_info(name, timeout=HUB_HEAD_TIMEOUT_S).sha or "")


def pin_revision(spec: DatasetSpec, head: Any = hub_head) -> DatasetSpec:
    """`spec`, with the Hub's current commit when it names none (T27).

    Unpinned, a corpus is keyed as "whatever the Hub serves", so a month-old
    cached build and a fresh one share a name and give the same positions
    different windows. Pinned before the cache is looked up, the old build is a
    miss and the commit can be reported, so the coordinator pins the job to it.
    Offline the spec comes back as it was: a cached corpus is better than none,
    and the Hub was needed to build one anyway.
    """
    if spec.kind != "hf" or spec.revision:
        return spec
    try:
        sha = head(spec.name)
    except Exception as exc:  # noqa: BLE001 - any failure to ask is "not now"
        log.warning("could not ask the Hub for a dataset's commit",
                    name=spec.name, why=str(exc)[:200])
        return spec
    return replace(spec, revision=sha) if sha else spec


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

    if Path(spec.name).exists():
        # `owner/name` relative to the working folder is a folder too, and
        # `load_dataset` takes the folder before the Hub.
        raise DatasetError(f"{spec.source} is also a local folder here, and is not read")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetError(
            f"streaming {spec.source} needs the `datasets` package, which is in "
            f"the `gpu` extra: {exc}. Upload the corpus as a file instead, or "
            f"install it."
        ) from exc

    stream = load_dataset(
        spec.name,
        spec.config or None,
        split=spec.split,
        streaming=True,
        revision=spec.revision or None,
    )
    log.info(
        "streaming dataset",
        name=spec.name, config=spec.config or "-",
        revision=spec.revision or "head", split=spec.split,
    )
    for row in stream:
        yield json.dumps(row)


class Documents:
    """The corpus's documents, tokenised one at a time as they are read.

    This used to be `tokenise`, which returned `(documents, masks, counts)` -
    every id in the corpus, resident, before a single one was written. That is
    the first of the four full copies the old build path held (see
    `daemon.data.store.Writer`), and on a 100M-token corpus it is roughly a
    gigabyte before packing has even started.

    A generator instead. The counts are only complete once iteration is, which
    is exactly when the caller needs them - it logs them after writing the file.

    Prompt and completion are tokenised **separately and concatenated**, rather
    than tokenised together and split by character offset: a tokeniser can merge
    the last character of a prompt with the first of a completion into one token,
    and a boundary computed from offsets then lands inside it. The concatenation
    can differ from tokenising the joined string by a token at the seam, which is
    the correct trade - a token at the seam is a rounding error, a mask off by
    one trains the model on its own prompt.
    """

    def __init__(self, spec: DatasetSpec, tokenizer: Any, uploads: Path):
        self.spec = spec
        self._tokenizer = tokenizer
        self._uploads = uploads
        self.counts = {"read": 0, "used": 0, "skipped": 0}

    def __iter__(self) -> Iterator[tuple[list[int], list[bool]]]:
        """`(ids, scored)` per usable document. Skips what does not fit the spec.

        A corpus of a hundred thousand documents will have records that do not
        parse or do not carry the named fields, and failing the job over one is
        worse than dropping it. The count is reported, so a spec that matches
        nothing is visible rather than producing an empty corpus and a confident
        loss curve.
        """
        self.counts = {"read": 0, "used": 0, "skipped": 0}
        tok = self._tokenizer
        for record in records(read_lines(self.spec, self._uploads)):
            if self.counts["used"] >= self.spec.max_documents:
                break
            self.counts["read"] += 1
            got = parts(record, self.spec)
            if got is None:
                self.counts["skipped"] += 1
                continue
            prompt, completion = got
            prompt_ids = tok(prompt, add_special_tokens=False).input_ids if prompt else []
            completion_ids = tok(completion, add_special_tokens=False).input_ids
            if not completion_ids:
                self.counts["skipped"] += 1
                continue
            self.counts["used"] += 1
            yield (
                list(prompt_ids) + list(completion_ids),
                [False] * len(prompt_ids) + [True] * len(completion_ids),
            )
        log.info("corpus read", source=self.spec.source, fmt=self.spec.fmt, **self.counts)

    def empty(self) -> DatasetError:
        """The error for a spec that matched nothing. Raised by the caller,
        which is the only thing that knows iteration has finished."""
        return DatasetError(
            f"{self.spec.source} produced no usable documents out of "
            f"{self.counts['read']} record(s). Check `format` and the field "
            f"names: a {self.spec.fmt!r} job needs "
            f"{'a text field' if self.spec.fmt == 'text' else 'a prompt and a completion'}."
        )
