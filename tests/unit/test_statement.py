"""The pool's word that a machine may coordinate it (D37, Sprint U, step 4).

Authority moves by certificate and never by the pool's key. A machine that
takes over shows a statement the pool signed while it could still speak, and
every other machine checks it against the pool id it has held since it joined.
A copied key would be good for ever in every hand that held it; a statement
names one machine and runs out.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daemon.models import identity
from daemon.models.pool import STATEMENT_TTL_S, Pool, PoolError, verify_statement

FIXTURE = Path(__file__).resolve().parents[2] / "worker" / "coord.selftest.json"
MADE_AT = 1_999_395_200


def a_device(seed: bytes = bytes(range(32, 64))) -> tuple[str, bytes]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes_raw()
    return identity.device_id(key), key


def test_the_statement_the_worker_checks_itself_against_is_what_this_pool_makes():
    """`worker/src/pool.rs` verifies this file. If the two ever disagree about
    what is under the signature, that test passes on a stale file."""
    held = json.loads(FIXTURE.read_text())
    pool = Pool(bytes(range(32)))
    assert held == {"pool_id": pool.pool_id,
                    "statement": pool.may_coordinate(*a_device(), at=MADE_AT)}
    assert held["statement"]["expires"] == MADE_AT + STATEMENT_TTL_S
    verify_statement(pool.pool_id, held["statement"], at=MADE_AT)


@pytest.mark.parametrize(("change", "says"), [
    ({"expires": MADE_AT + 2 * 604800}, "not signed by the pool"),
    ({"device_key": "3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29"}, "not that device's"),
    ({"pool_key": "3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29"}, "another pool's"),
    ({"signature": "00" * 64}, "not signed by the pool"),
    ({"signature": "zz"}, "not one"),
    ({"expires": "soon"}, "not one"),
    ({"expires": True}, "not one"),
    ({"device_id": None}, "not that device's"),
])
def test_a_statement_that_was_changed_is_no_word_at_all(change, says):
    pool = Pool(bytes(range(32)))
    statement = {**pool.may_coordinate(*a_device(), at=MADE_AT), **change}
    with pytest.raises(PoolError, match=says):
        verify_statement(pool.pool_id, statement, at=MADE_AT)


def test_a_statement_runs_out_and_is_about_one_pool_and_one_machine():
    pool = Pool(bytes(range(32)))
    statement = pool.may_coordinate(*a_device(), at=MADE_AT)
    with pytest.raises(PoolError, match="run out"):
        verify_statement(pool.pool_id, statement, at=statement["expires"])
    with pytest.raises(PoolError, match="another pool's"):
        verify_statement(Pool(bytes(range(1, 33))).pool_id, statement, at=MADE_AT)
    with pytest.raises(PoolError, match="not one"):
        verify_statement(pool.pool_id, {}, at=MADE_AT)
    # And the pool will not sign a key under another machine's name.
    other_id, _ = a_device(bytes(range(64, 96)))
    with pytest.raises(PoolError, match="not that device's"):
        pool.may_coordinate(other_id, a_device()[1])
