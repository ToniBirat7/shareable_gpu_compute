"""The coordinator works out each file's digest once per version (T12).

There were two caches: `_file_digest`, which forgot everything once it held 64
files, and `_digest_of`, which nothing bounded and no lock guarded. A standby
asks for the digests of every unfinished job's files at each heartbeat
(`/replica/files`), so a pool holding more than 64 had every file read again
each time.
"""

from __future__ import annotations

import os

import pytest

from daemon.api import transfer


@pytest.fixture
def counted(monkeypatch):
    reads: list[str] = []
    real = transfer._sha256_of

    def counting(path, digest=None):
        reads.append(str(path))
        return real(path, digest)

    monkeypatch.setattr(transfer, "_sha256_of", counting)
    transfer._digests.clear()
    yield reads
    transfer._digests.clear()


def test_a_pool_with_more_than_64_files_reads_each_once(tmp_path, counted):
    files = []
    for i in range(200):
        f = tmp_path / f"shard-{i}.safetensors"
        f.write_bytes(i.to_bytes(4, "big"))
        files.append(f)
    first = [transfer._file_digest(f) for f in files]
    again = [transfer._file_digest(f) for f in files]
    assert again == first
    assert len(counted) == len(files), "a file was read again with nothing changed"


def test_a_file_replaced_in_place_is_read_again_and_the_old_answer_dropped(tmp_path, counted):
    f = tmp_path / "global.safetensors"
    f.write_bytes(b"one")
    before = transfer._file_digest(f)
    f.write_bytes(b"two!")
    os.utime(f, ns=(1, 1))
    after = transfer._file_digest(f)
    assert before != after
    assert len(counted) == 2
    assert len(transfer._digests) == 1, "an old version of a file is kept beside the new"
