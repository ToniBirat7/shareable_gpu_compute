"""What a machine shows to take a pool over, and what refuses it (D37, Sprint U, step 5).

`daemon/election.json` is the cases `worker/src/election.rs` is held to. They
are made here, from fixed keys, and a test holds the file to what this makes:

    ./scripts/ops/test.sh uv run python -m tests.unit.test_election 2>/dev/null > daemon/election.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from daemon.models import election
from daemon.models.pool import Pool, PoolError

FIXTURE = Path(election.__file__).parents[1] / "election.json"
AT = 1_999_395_200
POOL = Pool(bytes(range(32)))
SEEDS = [bytes([k]) * 32 for k in range(1, 7)]


def device(seed: bytes) -> tuple[str, bytes]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes_raw()
    from daemon.models import identity

    return identity.device_id(key), key


IDS = [device(s)[0] for s in SEEDS]


def claim(voters: list[int], roster: list[int], term: int = 4, candidate: int = 0,
          made: int = AT) -> dict[str, Any]:
    """Machine `candidate` claiming the pool with ballots from `voters`."""
    who = IDS[candidate]
    return {
        "term": term,
        "statement": POOL.may_coordinate(*device(SEEDS[candidate]), at=AT),
        "roster": POOL.roster_word([IDS[i] for i in roster], at=made),
        "ballots": [election.ballot(SEEDS[i], POOL.pool_id, term, who) for i in voters],
    }


def cases() -> list[dict[str, Any]]:
    five = [0, 1, 2, 3, 4]
    out: list[dict[str, Any]] = []

    def add(name: str, made: dict[str, Any], says: str | None = None, votes: int = 0,
            of: int = 0, at: int = AT, not_before: int = 0) -> None:
        out.append({"name": name, "claim": made, "at": at, "not_before": not_before,
                    "says": says, "votes": votes, "of": of,
                    "elected": says is None and votes * 2 > of})

    add("three of five elect it", claim([0, 1, 2], five), votes=3, of=5)
    add("all five", claim(five, five), votes=5, of=5)
    add("two of five verify and elect nobody", claim([0, 1], five), votes=2, of=5)
    add("two of four is half, and half is not more", claim([0, 1], [0, 1, 2, 3]), votes=2, of=4)
    add("one machine left of two, by a person", claim([0], [0, 1]), votes=1, of=2)
    add("no ballots at all", claim([], five), votes=0, of=5)
    add("the only machine in the pool, by its own ballot", claim([0], [0]), votes=1, of=1)
    add("a roster made when this machine's was", claim([0, 1, 2], five), votes=3, of=5,
        not_before=AT)

    add("a ballot from a machine that is not in the pool", claim([0, 1, 5], five),
        "not in the roster")
    add("a machine that voted twice", claim([0, 1, 1], five), "voted twice")
    bad = claim([0, 1, 2], five)
    bad["ballots"][2] = election.ballot(SEEDS[2], POOL.pool_id, 5, IDS[0])
    add("a ballot for another term", bad, "another term")
    bad = claim([0, 1, 2], five)
    bad["ballots"][2] = election.ballot(SEEDS[2], POOL.pool_id, 4, IDS[1])
    add("a ballot for another machine", bad, "another machine")
    bad = claim([0, 1, 2], five)
    bad["ballots"][2]["signature"] = bad["ballots"][1]["signature"]
    add("a ballot under a signature that is not its voter's", bad, "not signed by its voter")
    bad = claim([0, 1, 2], five)
    bad["ballots"][2]["voter_key"] = bad["ballots"][1]["voter_key"]
    add("a ballot naming another machine's key", bad, "not its voter's")
    bad = claim([0, 1, 2], five)
    bad["ballots"][2]["signature"] = "zz"
    add("a ballot whose signature is not one", bad, "not one")

    bad = claim([0, 1], five)
    bad["roster"]["ids"] = bad["roster"]["ids"][:3]
    add("a roster with machines taken out to make two a majority", bad,
        "roster is not signed")
    bad = claim([0, 1, 2], five)
    bad["roster"]["made"] += 1
    add("a roster said to be newer than it is", bad, "roster is not signed")
    add("a roster older than the one held here", claim([0], [0], made=AT - 60),
        "older than the one held here", not_before=AT)
    add("a candidate that is not in the roster", claim([1, 2, 3], [1, 2, 3, 4]),
        "candidate is not in the roster")
    bad = claim([0, 1, 2], five)
    bad["roster"] = Pool(bytes(range(1, 33))).roster_word(IDS[:5], at=AT)
    add("a roster another pool signed", bad, "roster is another pool's")
    bad = claim([0, 1, 2], five)
    bad["roster"]["ids"] = [*bad["roster"]["ids"], bad["roster"]["ids"][0]]
    add("a roster naming a machine twice", bad, "names a machine twice")

    made = claim([0, 1, 2], five)
    add("the pool's word run out", made, "run out", at=made["statement"]["expires"])
    bad = claim([0, 1, 2], five)
    bad["statement"] = POOL.may_coordinate(*device(SEEDS[1]), at=AT)
    add("the pool's word about another machine", bad, "another machine")
    bad = claim([0, 1, 2], five)
    del bad["ballots"]
    add("no ballots to count", bad, "not one")
    bad = claim([0, 1, 2], five)
    bad["term"] = "4"
    add("a term that is not a number", bad, "not one")
    return out


def made() -> dict[str, Any]:
    return {"pool_id": POOL.pool_id, "cases": cases()}


CASES = cases()


def test_the_cases_the_worker_is_held_to_are_what_this_makes():
    """If the two ever disagree about what is under a signature, the worker's
    test passes on a stale file."""
    assert json.loads(FIXTURE.read_text()) == made()


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_a_claim_is_counted_or_refused_as_the_cases_say(case):
    args = (POOL.pool_id, case["claim"], case["at"], case["not_before"])
    if case["says"] is not None:
        with pytest.raises(PoolError, match=case["says"]):
            election.tally(*args)
        return
    counted = election.tally(*args)
    assert (counted.votes, counted.of, counted.elected) == (
        case["votes"], case["of"], case["elected"])
    assert counted.term == case["claim"]["term"]
    assert counted.device_id == IDS[0]
    assert counted.device_key == device(SEEDS[0])[1].hex()


def test_a_claim_verifies_only_for_the_pool_it_is_about():
    with pytest.raises(PoolError, match="another pool's"):
        election.tally(Pool(bytes(range(1, 33))).pool_id, claim([0, 1, 2], [0, 1, 2]), AT)


def test_the_roster_is_the_same_roster_in_whatever_order_it_was_read():
    word = POOL.roster_word([IDS[2], IDS[0], IDS[1]], at=AT)
    assert word["ids"] == sorted(IDS[:3])
    turned = {**word, "ids": list(reversed(word["ids"]))}
    assert election.verify_roster(POOL.pool_id, turned) == (turned["ids"], AT)


def test_a_ballot_is_for_one_candidate_at_one_term_in_one_pool():
    cast = election.ballot(SEEDS[1], POOL.pool_id, 4, IDS[0])
    assert cast["voter"] == IDS[1]
    said = election.ballot_message(POOL.pool_id, 4, IDS[0], IDS[1])
    assert said == f"DSCP-BALLOT-V1:{POOL.pool_id}:4:{IDS[0]}:{IDS[1]}".encode()
    from daemon.models import identity

    key, signature = bytes.fromhex(cast["voter_key"]), bytes.fromhex(cast["signature"])
    assert identity.verify(key, signature, said)
    assert not identity.verify(key, signature, election.ballot_message(POOL.pool_id, 5, IDS[0], IDS[1]))


def a_regent(voters: list[int], roster: list[int], monkeypatch) -> election.Regent:
    """Machine 0 coordinating in place of the pool, at the fixture's moment."""
    monkeypatch.setattr(election.time, "time", lambda: AT + 5)
    rows = [{"id": IDS[i], "may_coordinate": POOL.may_coordinate(*device(SEEDS[i]), at=AT)}
            for i in roster[:2]]
    return election.Regent(SEEDS[0], claim(voters, roster), rows, name="lab")


def test_a_machine_that_took_over_is_the_pool_by_id_and_itself_by_key(monkeypatch):
    regent = a_regent([0, 1, 2], [0, 1, 2, 3, 4], monkeypatch)
    assert regent.pool_id == POOL.pool_id
    assert regent.public_key == device(SEEDS[0])[1] != POOL.public_key
    assert regent.term == 4
    # Its certificate is for its own key, which is what the claim names.
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(regent.certificate()[0])
    assert cert.public_key().public_bytes_raw().hex() == regent.claim["statement"]["device_key"]
    # And what it shows is what any machine can count.
    assert election.tally(POOL.pool_id, regent.claim, AT).elected


def test_it_repeats_the_pools_words_and_gives_none_of_its_own(monkeypatch):
    regent = a_regent([0], [0, 1, 2], monkeypatch)
    held = regent.may_coordinate(*device(SEEDS[1]))
    assert held == POOL.may_coordinate(*device(SEEDS[1]), at=AT)
    # A machine the pool never spoke for gets no word from this one.
    with pytest.raises(PoolError, match="only that one can"):
        regent.may_coordinate(*device(SEEDS[2]))
    # Nor one that has run out, however this machine came to hold it.
    monkeypatch.setattr(election.time, "time", lambda: held["expires"])
    with pytest.raises(PoolError, match="only that one can"):
        regent.may_coordinate(*device(SEEDS[1]))
    # The roster is the last the pool signed, whoever is here now.
    assert regent.roster_word([IDS[5]]) == regent.claim["roster"]


def test_it_invites_nobody(monkeypatch):
    regent = a_regent([0], [0, 1], monkeypatch)
    with pytest.raises(PoolError, match="only that one can invite"):
        regent.mint_invite()
    token, _ = POOL.mint_invite()
    assert POOL.invite_tier(token) == 2 and regent.invite_tier(token) is None


def test_a_claim_that_is_another_machines_or_has_run_out_starts_nothing(monkeypatch):
    monkeypatch.setattr(election.time, "time", lambda: AT + 5)
    with pytest.raises(PoolError, match="another machine's, not this one's"):
        election.Regent(SEEDS[1], claim([0], [0, 1]))
    with pytest.raises(PoolError, match="not one"):
        election.Regent(SEEDS[0], {"term": 4})
    made = claim([0], [0, 1])
    monkeypatch.setattr(election.time, "time", lambda: made["statement"]["expires"])
    with pytest.raises(PoolError, match="run out"):
        election.Regent(SEEDS[0], made)


def a_roster(may: list[int], size: int = 5) -> list[dict[str, Any]]:
    """The rows of a copy: machines `may` hold the pool's word, each at an
    address named after its number."""
    rows: list[dict[str, Any]] = [
        {"id": IDS[i], "addrs": [f"10.0.0.{i}"], "host": f"10.0.0.{i}"} for i in range(size)
    ]
    for i in may:
        rows[i]["may_coordinate"] = POOL.may_coordinate(*device(SEEDS[i]), at=AT)
    return rows


def test_the_machine_that_made_the_pool_finds_it_has_moved_on(monkeypatch):
    monkeypatch.setattr(election.time, "time", lambda: AT + 5)
    elected = claim([0, 1, 2], [0, 1, 2, 3, 4], term=4)
    asked: list[str] = []

    def ask(base: str) -> dict[str, Any] | None:
        asked.append(base)
        return elected if base == "http://10.0.0.0:47615" else None

    found = election.moved_on(POOL.pool_id, a_roster([0, 1]), 47615, 3, ask)
    assert found is not None
    counted, base = found
    assert (counted.term, counted.votes, counted.of, base) == (4, 3, 5, "http://10.0.0.0:47615")
    # Every machine of the last copy is asked, whatever the copy said of it.
    assert sorted(asked) == [f"http://10.0.0.{i}:47615" for i in range(5)]
    # A term this machine already serves at, or is past, is not a move.
    assert election.moved_on(POOL.pool_id, a_roster([0, 1]), 47615, 4, ask) is None


def test_what_is_not_a_majoritys_claim_moves_nothing(monkeypatch):
    monkeypatch.setattr(election.time, "time", lambda: AT + 5)

    def never(_base: str) -> None:
        return None

    assert election.moved_on(POOL.pool_id, a_roster([0]), 47615, 1, never) is None
    assert election.moved_on(POOL.pool_id, a_roster([]), 47615, 1, never) is None
    # A person's takeover, with one ballot of five.
    assert election.moved_on(POOL.pool_id, a_roster([0]), 47615, 1,
                             lambda _b: claim([0], [0, 1, 2, 3, 4])) is None
    # But a maker reclaiming the pool (elected_only=False) finds even a minority stand-in.
    assert election.moved_on(POOL.pool_id, a_roster([0]), 47615, 1,
                             lambda _b: claim([0], [0, 1, 2, 3, 4]), elected_only=False) is not None
    # A claim that does not verify, and one shown by another machine than its own.
    forged = claim([0, 1, 2], [0, 1, 2, 3, 4])
    forged["ballots"][2]["signature"] = forged["ballots"][1]["signature"]
    assert election.moved_on(POOL.pool_id, a_roster([0]), 47615, 1, lambda _b: forged) is None
    assert election.moved_on(POOL.pool_id, a_roster([1])[1:], 47615, 1,
                             lambda _b: claim([0, 1, 2], [0, 1, 2, 3, 4])) is None
    # An address in IPv6 is asked in brackets.
    rows = a_roster([0], size=1)
    rows[0]["addrs"], rows[0]["host"] = ["fe80::1"], ""
    seen: list[str] = []
    election.moved_on(POOL.pool_id, rows, 47615, 1, lambda b: seen.append(b))
    assert seen == ["http://[fe80::1]:47615"]


def test_the_pool_is_handed_back_only_to_its_key_and_only_it_can_read_it(monkeypatch):
    regent = a_regent([0, 1, 2], [0, 1, 2, 3, 4], monkeypatch)
    counted = election.tally(POOL.pool_id, regent.claim, AT)
    asked, mine = election.ask_back(POOL, at=AT)
    answer, key = election.hand_over(regent, asked, b"the pool's state", at=AT + 30)
    assert answer["term"] == 4 and b"the pool's state" not in bytes.fromhex(answer["state"])
    assert election.taken_back(POOL.pool_id, counted, mine, asked, answer) == (b"the pool's state", key)
    # Asked by any other key, or too long ago, or changed on the way.
    other, _ = election.ask_back(Pool(bytes(range(1, 33))), at=AT)
    with pytest.raises(PoolError, match="not signed by the pool's key"):
        election.hand_over(regent, other, b"x", at=AT)
    with pytest.raises(PoolError, match="last two minutes"):
        election.hand_over(regent, asked, b"x", at=AT + 600)
    swapped = {**asked, "ephemeral": other["ephemeral"]}
    with pytest.raises(PoolError, match="not signed by the pool's key"):
        election.hand_over(regent, swapped, b"x", at=AT)
    # An answer some other machine sealed, or one that was changed, is refused.
    last = "00" if answer["signature"][-2:] != "00" else "11"
    forged = {**answer, "signature": answer["signature"][:-2] + last}
    with pytest.raises(PoolError, match="not from the machine coordinating"):
        election.taken_back(POOL.pool_id, counted, mine, asked, forged)
    flipped = {**answer, "state": ("00" if answer["state"][:2] != "00" else "11") + answer["state"][2:]}
    with pytest.raises(PoolError, match="did not arrive whole"):
        election.taken_back(POOL.pool_id, counted, mine, asked, flipped)
    # And whoever reads the request cannot open the answer.
    _, eavesdropper = election.ask_back(POOL, at=AT)
    with pytest.raises(PoolError, match="did not arrive whole"):
        election.taken_back(POOL.pool_id, counted, eavesdropper, asked, answer)


def test_a_job_file_comes_back_in_pieces_only_the_shared_key_opens(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr(election, "FILE_CHUNK", 1000)
    data = bytes(range(256)) * 10
    (tmp_path / "w").write_bytes(data)
    key = b"k" * 32
    sent = b"".join(election.seal_file(key, "j1", "w", tmp_path / "w"))
    assert len(sent) == 3 * 4 + len(data) + 3 * 16 and data[:64] not in sent

    def opened(wire: bytes, k: bytes = key, job: str = "j1", name: str = "w") -> bytes:
        out = io.BytesIO()
        election.open_file(k, job, name, io.BytesIO(wire).read, out)
        return out.getvalue()

    assert opened(sent) == data
    # Another key, another file's name, a changed byte, a cut piece: refused.
    for wrong in (dict(k=b"x" * 32), dict(name="v"), dict(job="j2")):
        with pytest.raises(PoolError, match="changed on the way"):
            opened(sent, **wrong)
    with pytest.raises(PoolError, match="changed on the way"):
        opened(sent[:20] + bytes([sent[20] ^ 1]) + sent[21:])
    with pytest.raises(PoolError, match="middle of a piece"):
        opened(sent[:-5])
    # A whole piece left off is not seen here: the digest the state carries is what catches it.
    assert opened(sent[: 4 + 1016]) == data[:1000]
    (tmp_path / "empty").write_bytes(b"")
    assert list(election.seal_file(key, "j1", "empty", tmp_path / "empty")) == []


if __name__ == "__main__":
    print(json.dumps(made(), indent=1))
