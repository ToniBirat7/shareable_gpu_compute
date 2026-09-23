"""Documentation integrity.

Docs rot silently. Nothing fails when a file is renamed and six prose references
still point at the old name, or when a new document is written and never listed
anywhere, so the only way to find it is for someone to go looking. These checks
make that a test failure instead.

The Docker image copies `daemon/` and `tests/` but not `docs/`, so this file
asserts the tree is present rather than skipping when it is not. A skip here
would be the exact false green CLAUDE.md already warns about for unmounted
source: the suite goes green while checking nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
INDEX = DOCS / "README.md"

# Files that are not part of the documentation set.
NOT_DOCS = {"README.md", "CLAUDE.md", "MEMORY.md", "SCHEMA.md", "CHANGELOG.md"}


def all_docs() -> list[Path]:
    return sorted(p for p in DOCS.rglob("*.md") if p.name != "README.md")


def prose_sources() -> list[Path]:
    """Everywhere a doc might be referenced from."""
    # AGENTS.md included deliberately: it was missed here, drifted out of date,
    # and ended up contradicting a locked decision with nothing to catch it.
    files = [REPO / "README.md", REPO / "CLAUDE.md", REPO / "AGENTS.md", INDEX]
    files += list(DOCS.rglob("*.md"))
    files += list((REPO / "daemon").rglob("*.py"))
    files += list((REPO / "scripts").rglob("*.py"))
    return [f for f in files if f.is_file()]


# ───────────────────── the tree is actually here ─────────────────────


def test_the_docs_tree_is_present():
    """Fails rather than skips. A skip would pass while checking nothing."""
    assert DOCS.is_dir(), (
        "docs/ is missing. In the container it must be mounted:\n"
        '  -v "$(pwd)/docs:/app/docs:ro"'
    )
    assert INDEX.is_file(), "docs/README.md is the index and must exist"
    assert len(all_docs()) > 5, "suspiciously few documents; is the mount partial?"


# ───────────────────── the index is complete ─────────────────────


def test_every_document_is_listed_in_the_index():
    """A document nobody can find is a document nobody maintains.

    **By path, never by bare filename.** Accepting `p.name` let a second
    `GOTCHAS.md` sit unlisted in `docs/` for a week, because the index already
    said `reference/GOTCHAS.md` and the name matched. Two documents with one
    name is exactly the case this has to catch.
    """
    index = INDEX.read_text()
    missing = [
        str(p.relative_to(DOCS)) for p in all_docs()
        if f"]({p.relative_to(DOCS)})" not in index
    ]
    assert not missing, (
        f"not listed in docs/README.md: {missing}\n"
        "Add them to the index, or delete them if they are stale."
    )


def test_every_link_in_the_index_resolves():
    text = INDEX.read_text()
    broken = []
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "#")):
            continue
        if not (INDEX.parent / target).resolve().exists():
            broken.append(target)
    assert not broken, f"broken links in the index: {broken}"


def test_the_index_is_reachable_from_the_project_instructions():
    assert "docs/README.md" in (REPO / "CLAUDE.md").read_text(), (
        "CLAUDE.md should point at the documentation index"
    )


# ───────────────────── no reference dangles ─────────────────────


def test_no_document_reference_points_at_a_missing_file():
    """Catches a rename that updated the file but not the prose.

    URLs are skipped: external projects have their own `docs/` and naming those
    is not a claim about ours.
    """
    known = {p.name for p in all_docs()} | {"README.md"}
    dangling: dict[str, set[str]] = {}
    for f in prose_sources():
        for line in f.read_text().split("\n"):
            if "http://" in line or "https://" in line:
                continue
            for ref in re.findall(r"docs/(?:[a-z]+/)?([A-Z][A-Z_0-9]*\.md)", line):
                if ref not in known and ref not in NOT_DOCS:
                    dangling.setdefault(ref, set()).add(f.name)
    assert not dangling, f"references to documents that do not exist: {dangling}"


def test_doc_paths_named_in_the_project_instructions_exist():
    """CLAUDE.md's table is the first thing read; a wrong path there misleads."""
    text = (REPO / "CLAUDE.md").read_text()
    broken = [
        m for m in re.findall(r"`(docs/[^`]+\.md)`", text)
        if not (REPO / m).exists()
    ]
    assert not broken, f"CLAUDE.md names documents that do not exist: {broken}"


# ───────────────────── house style ─────────────────────


@pytest.mark.parametrize("path", ["docs", "README.md", "CLAUDE.md", "AGENTS.md"])
def test_no_em_dashes(path):
    """A stated project convention, so it is enforced rather than remembered."""
    target = REPO / path
    files = sorted(target.rglob("*.md")) if target.is_dir() else [target]
    offenders = {
        str(f.relative_to(REPO)): f.read_text().count("—")
        for f in files
        if "—" in f.read_text()
    }
    assert not offenders, f"em dashes found (use a plain dash): {offenders}"


def test_every_spike_result_says_how_to_reproduce_it():
    """A measurement nobody can reproduce is an anecdote.

    Most spikes are a Python program under `scripts/spikes/`. Spike 3 is not:
    its subject is the Rust supervisor, so it points at `worker/` instead.
    Spike 8 is not either: its subject is a calibration that has to be re-run on
    every new piece of hardware, so the program lives with the other operational
    tools rather than with the one-off experiments. The requirement is a
    reproduction path, not a particular language or a particular directory.
    """
    scripts = {p.name for p in (REPO / "scripts" / "spikes").glob("*.py")}
    ops = {p.name for p in (REPO / "scripts" / "ops").glob("*.py")}
    missing = []
    for doc in sorted((DOCS / "spikes").glob("SPIKE*_RESULTS.md")):
        n = doc.name.split("_")[0].removeprefix("SPIKE").lower()
        if any(s.startswith(f"spike{n}") for s in scripts):
            continue
        text = doc.read_text()
        if "cargo" in text or "dscp-worker" in text or "worker/" in text:
            continue
        # A named tool that actually exists counts. A named tool that does not
        # is worse than nothing: it reads as reproducible and is not.
        if any(f"scripts/ops/{name}" in text for name in ops):
            continue
        missing.append(doc.name)
    assert not missing, (
        f"results with no reproduction path: {missing}. Name a script that "
        f"exists under scripts/, or the binary that produced them."
    )
