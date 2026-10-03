"""Tests for the duplex channel.

The first two tests are the reason the module exists: they demonstrate the
deadlock that blocking sends produce under a 1F1B exchange, and that the channel
does not have it. Everything else guards the machinery that makes that possible.

No torch here. The deadlock is a property of the transport, not of tensors.
"""

from __future__ import annotations

import contextlib
import socket
import threading

import pytest

from daemon.net.channel import Channel, ChannelClosed
from daemon.net.wire import KIND_JSON, WireError, send_frame

BIG = "x" * (4 << 20)  # bigger than any socket buffer


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    for s in (a, b):
        with contextlib.suppress(OSError):
            s.close()


def test_blocking_sends_in_both_directions_deadlock(pair):
    """Why this module exists.

    Under 1F1B, stage 0 sends activation k+1 before reading gradient k, and
    stage 1 sends gradient k before reading activation k+1. Both sit in sendall
    with nobody draining, and the run hangs with no error anywhere. Socket
    timeouts turn that hang into an exception so the test can observe it.
    """
    a, b = pair
    a.settimeout(2.0)
    b.settimeout(2.0)
    payload = b"z" * (4 << 20)
    failures: list[str] = []

    def blocking_send(sock):
        try:
            send_frame(sock, KIND_JSON, payload)
        except Exception as exc:  # noqa: BLE001 - the failure is the observation
            failures.append(type(exc).__name__)

    threads = [threading.Thread(target=blocking_send, args=(s,)) for s in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not any(t.is_alive() for t in threads)
    assert failures, "both sends should have stalled; that is the deadlock"


def test_a_channel_survives_that_same_pattern(pair):
    """The fix: neither side's send blocks its own reading."""
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        ca.send_json(BIG)
        cb.send_json(BIG)
        assert ca.recv()[1] == BIG
        assert cb.recv()[1] == BIG
    finally:
        ca.close()
        cb.close()


# ───────────────────────── ordering and accounting ─────────────────────────


def test_messages_arrive_in_the_order_they_were_sent(pair):
    """Microbatches are identified by position, so order is correctness."""
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        for k in range(20):
            ca.send_json({"microbatch": k})
        assert [cb.recv()[1]["microbatch"] for _ in range(20)] == list(range(20))
    finally:
        ca.close()
        cb.close()


def test_both_directions_run_at_once(pair):
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        for k in range(10):
            ca.send_json({"a": k})
            cb.send_json({"b": k})
        assert [cb.recv()[1]["a"] for _ in range(10)] == list(range(10))
        assert [ca.recv()[1]["b"] for _ in range(10)] == list(range(10))
    finally:
        ca.close()
        cb.close()


def test_bytes_are_counted_on_both_sides(pair):
    """Bandwidth is a measured quantity here, so the channel has to report it."""
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        ca.send_json({"payload": "y" * 10_000})
        cb.recv()
        ca.drain()
        assert ca.bytes_sent > 10_000
        assert cb.bytes_received >= 10_000
    finally:
        ca.close()
        cb.close()


def test_the_last_message_survives_the_sender_closing(pair):
    """A run ends by sending results and hanging up. Both must happen.

    This failed for real: the sender treated an empty outbox as flushed and then
    used a full shutdown, so the receiver got EOF instead of the final message
    after 24 completed training steps.
    """
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        ca.send_json({"done": True, "losses": [1.0, 0.5]})
        ca.close()
        kind, value = cb.recv()
        assert value == {"done": True, "losses": [1.0, 0.5]}
    finally:
        cb.close()


def test_a_burst_is_fully_flushed_before_close(pair):
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        for k in range(30):
            ca.send_json({"k": k})
        ca.close()
        assert [cb.recv()[1]["k"] for _ in range(30)] == list(range(30))
    finally:
        cb.close()


# ───────────────────────── failure, not hanging ─────────────────────────


def test_a_peer_going_away_raises_rather_than_hanging(pair):
    a, b = pair
    ca = Channel(a)
    try:
        b.close()
        with pytest.raises(ChannelClosed):
            for _ in range(200):
                ca.send_json({"still": "here"})
                ca.recv()
    finally:
        ca.close()


def test_a_frame_of_an_unknown_kind_is_refused(pair):
    a, b = pair
    cb = Channel(b)
    try:
        send_frame(a, 77, b"nonsense")
        with pytest.raises(Exception, match="unknown frame kind|channel failed"):
            cb.recv()
    finally:
        cb.close()


def test_recv_tensor_refuses_a_json_frame(pair):
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        ca.send_json({"not": "a tensor"})
        with pytest.raises(Exception, match="expected a tensor frame"):
            cb.recv_tensor()
    finally:
        ca.close()
        cb.close()


def test_the_outbox_is_bounded_so_a_stall_is_backpressure_not_growth(pair):
    """An unbounded queue would turn a slow link into unbounded memory.

    The queue depth is small on purpose: a stage that cannot ship its
    activations should block, which is a signal, rather than accumulate them,
    which is a later allocator failure with no obvious cause.
    """
    a, b = pair
    ca = Channel(a, queue_depth=2)
    blocked = threading.Event()

    def flood():
        # The channel is closed underneath this thread at the end of the test,
        # which is the arrangement, not a fault. Own the resulting error here
        # rather than let it surface as an unhandled thread exception.
        with contextlib.suppress(Exception):
            for _ in range(50):
                ca.send_json(BIG)
            blocked.set()

    t = threading.Thread(target=flood, daemon=True)
    t.start()
    t.join(timeout=3)
    assert not blocked.is_set(), "a bounded outbox must stall rather than absorb everything"

    cb = Channel(b)
    try:
        for _ in range(3):
            assert cb.recv()[1] == BIG
    finally:
        cb.close()
        ca.close()


# ───────────────────────── tensors, when torch exists ─────────────────────────

try:
    import torch
except ImportError:
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")


@needs_torch
def test_tensor_round_trip(pair):
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        t = torch.randn(2, 64, 128)
        ca.send_tensor(t)
        got = cb.recv_tensor()
        assert torch.equal(got, t)
    finally:
        ca.close()
        cb.close()


@needs_torch
def test_a_tensor_is_copied_at_send_time_not_at_write_time(pair):
    """The caller must be free to mutate or free its tensor immediately.

    Encoding on the writer thread would let the next microbatch overwrite an
    activation that has not been serialised yet, which would corrupt silently.
    """
    a, b = pair
    ca, cb = Channel(a), Channel(b)
    try:
        t = torch.ones(4, 4)
        ca.send_tensor(t)
        t.mul_(999)  # mutate immediately after handing it over
        assert torch.equal(cb.recv_tensor(), torch.ones(4, 4))
    finally:
        ca.close()
        cb.close()


@needs_torch
def test_several_named_tensors_ride_in_one_frame(pair):
    """What carries the labels alongside the activation. One frame rather than
    two: two sends are two messages a peer must read in the right order, and a
    frame carrying both cannot be split by a partial read."""
    a, b = pair
    with Channel(a) as tx, Channel(b) as rx:
        tx.send_tensors({
            "h": torch.randn(2, 8, 16),
            "labels": torch.randint(0, 100, (2, 8), dtype=torch.long),
        })
        got = rx.recv_tensors("h", "labels")

    assert got["h"].shape == (2, 8, 16)
    assert got["labels"].shape == (2, 8) and got["labels"].dtype is torch.long


@needs_torch
def test_a_frame_missing_a_required_tensor_is_an_error_not_a_key_error(pair):
    """A stage that receives an activation with no labels cannot compute a loss,
    and finding that out as a KeyError three frames deeper helps nobody."""
    a, b = pair
    with Channel(a) as tx, Channel(b) as rx, pytest.raises(WireError, match="missing"):
        tx.send_tensors({"h": torch.randn(2, 4)})
        rx.recv_tensors("h", "labels")


@needs_torch
def test_the_labels_cost_almost_nothing_beside_the_activation(pair):
    """The whole basis for choosing this over ringing the pipeline: about 5 KB
    against a megabyte, so the honest option is also the cheap one."""
    a, b = pair
    activation = torch.randn(2, 256, 2048)          # 4 MB at float32
    labels = torch.randint(0, 100, (2, 256), dtype=torch.long)
    with Channel(a) as tx, Channel(b) as rx:
        tx.send_tensors({"h": activation, "labels": labels})
        rx.recv_tensors("h", "labels")
        tx.drain()
        with_labels = tx.bytes_sent

    a2, b2 = socket.socketpair()
    try:
        with Channel(a2) as tx2, Channel(b2) as rx2:
            tx2.send_tensors({"h": activation})
            rx2.recv_tensors("h")
            tx2.drain()
            without = tx2.bytes_sent
    finally:
        a2.close()
        b2.close()

    overhead = with_labels - without
    assert overhead < without * 0.01, (
        f"labels added {overhead} bytes to {without}, over 1%"
    )


# ─────────── blocked time, split for the time account (D38) ───────────


def test_time_blocked_before_a_frame_starts_is_wait_and_not_wire(pair):
    """A peer that has not sent yet is a peer still computing, or a slow link
    for a small frame; either way no bytes were in flight."""
    import time

    a, b = pair
    with Channel(a) as left, Channel(b) as right:
        def late() -> None:
            time.sleep(0.25)
            left.send_json({"n": 1})

        threading.Thread(target=late, daemon=True).start()
        assert right.recv() == (KIND_JSON, {"n": 1})
        assert 0.2 < right.wait_s < 1.0
        assert right.wire_s < 0.05


def test_time_blocked_while_a_frame_is_arriving_is_wire(pair):
    """Half a frame, a pause, the other half: the pause is the wire's."""
    import time

    class Collect:
        def __init__(self) -> None:
            self.raw = b""

        def sendall(self, data) -> None:
            self.raw += bytes(data)

    wire = Collect()
    send_frame(wire, KIND_JSON, ('"' + "x" * 100_000 + '"').encode())  # type: ignore[arg-type]
    a, b = pair
    with Channel(b) as right:
        def trickle() -> None:
            a.sendall(wire.raw[:50_000])
            time.sleep(0.25)
            a.sendall(wire.raw[50_000:])

        threading.Thread(target=trickle, daemon=True).start()
        kind, value = right.recv()
        assert kind == KIND_JSON and len(value) == 100_000
        assert 0.2 < right.wire_s < 1.0
        assert right.wait_s < 0.15


def test_a_frame_that_was_already_here_cost_the_caller_nothing(pair):
    import time

    a, b = pair
    with Channel(a) as left, Channel(b) as right:
        left.send_json({"n": 1})
        time.sleep(0.2)                    # arrives while nobody is waiting
        right.recv()
        assert right.wire_s == 0.0
        assert right.wait_s < 0.05
