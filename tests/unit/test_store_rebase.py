"""Every file a store's rows name is under that store's own `shards/`.

`_rebase` kept any row whose path existed, and the resume route serves the row's
file as it stands: a copy of the database a standby was given (D37) naming
`~/.ssh/id_ed25519` was served to whoever asked for that job's checkpoint after
the takeover (trust review, 2026-11-08).
"""

from __future__ import annotations

from daemon.store.sqlite import Store


def reopened(db, put) -> Store:
    store = Store(db)
    put(store)
    store.close()
    return Store(db)


def test_a_row_naming_a_file_outside_the_shards_is_not_served(tmp_path):
    key = tmp_path / "home" / ".ssh" / "id_ed25519"
    key.parent.mkdir(parents=True)
    key.write_bytes(b"private")
    store = reopened(tmp_path / "coord" / "orchestrator.db",
                     lambda s: s.put_resume("j1", b"", 4, 1.0, path=str(key)))
    try:
        got = store.resume_path("j1")
        assert got is not None and got[0] != key
        assert got[0].is_relative_to((tmp_path / "coord" / "shards").resolve()), got
        assert store.resume_step("j1") is None, "the file it now names is not there"
    finally:
        store.close()


def test_another_machines_path_finds_the_file_of_that_name_here(tmp_path):
    here = tmp_path / "coord" / "shards" / "j1"
    here.mkdir(parents=True)
    (here / "resume-j1.safetensors").write_bytes(b"w")
    store = reopened(tmp_path / "coord" / "orchestrator.db", lambda s: s.put_resume(
        "j1", b"", 4, 1.0, path="/home/someone/dscp/shards/j1/resume-j1.safetensors"))
    try:
        assert store.resume_path("j1") == ((here / "resume-j1.safetensors").resolve(), 4)
    finally:
        store.close()


def test_a_row_inside_the_shards_is_left_as_it_is(tmp_path):
    here = tmp_path / "coord" / "shards" / "j1"
    here.mkdir(parents=True)
    mine = here / "resume.safetensors"
    mine.write_bytes(b"w")
    store = reopened(tmp_path / "coord" / "orchestrator.db",
                     lambda s: s.put_resume("j1", b"", 4, 1.0, path=str(mine)))
    try:
        assert store.resume_path("j1") == (mine, 4)
    finally:
        store.close()


def test_a_job_id_cannot_walk_the_rebased_path_out(tmp_path):
    key = tmp_path / "id_ed25519"
    key.write_bytes(b"private")
    store = reopened(tmp_path / "coord" / "orchestrator.db",
                     lambda s: s.put_resume("../..", b"", 4, 1.0, path=str(key)))
    try:
        assert store.resume_path("../..") is None
    finally:
        store.close()
