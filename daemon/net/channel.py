"""A duplex framed channel: I/O on its own threads, so compute never waits on it.

`wire.py` is blocking and correct for one message at a time, which is all a
single-microbatch pipeline needs. 1F1B does not have that shape. Stage 0 sends
activation 1 before it receives gradient 0, and stage 1 sends gradient 0 before
it reads activation 1. With blocking sockets and megabyte frames, both ends end
up inside `sendall` with nobody reading, and the run hangs with no error on
either side.

That deadlock is invisible to `schedule.simulate()`, which assumes a message
handed to the transport is delivered. It is a property of the transport, not the
schedule, and it is why this exists.

The second reason is the actual goal of microbatching. Overlap requires the
network to move activation k+1 *while* the GPU computes k. A blocking send in
the compute loop serialises exactly the two things the schedule just arranged to
run at once.

So: a writer thread draining an outbox, a reader thread filling an inbox, and a
compute loop that only ever touches queues. Failures on either thread are held
and re-raised on the next call, because a background thread that dies quietly is
worse than one that fails loudly.
"""

from __future__ import annotations

import contextlib
import json
import queue
import socket
import threading
import time
from typing import Any

from daemon.net.wire import (
    HEADER_BYTES,
    KIND_JSON,
    KIND_RAW,
    MAX_FRAME,
    TAG_BYTES,
    Seal,
    WireError,
    decode_payload,
    encode_raw,
    is_tensors,
    recv_frame,
    send_parts,
)

# Bounded on purpose. An unbounded outbox would let a fast stage queue every
# microbatch it has, which converts a bandwidth shortfall into memory growth and
# hides it until an allocator fails. Blocking on a full queue is the honest
# behaviour: it is backpressure, and the pipeline is meant to feel it.
DEFAULT_QUEUE_DEPTH = 8


class ChannelClosed(WireError):
    """The peer went away, or we shut down while something was waiting."""


class Channel:
    """Full-duplex framed messaging over one socket."""

    def __init__(
        self,
        sock: socket.socket,
        max_frame: int = MAX_FRAME,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
        seal: Seal | None = None,
    ):
        self._sock = sock
        # Sealing is on the two I/O threads with the socket, so the cipher's
        # pass over a frame overlaps compute as the frame's transfer does.
        self._seal = seal
        self._max_frame = max_frame
        # Outgoing frames are lists of buffers (`wire.send_parts`), so a tensor
        # is never assembled into one payload just to be sent.
        self._outbox: queue.Queue[tuple[int, list[Any]] | None] = queue.Queue(queue_depth)
        # A frame, and when it began and finished arriving.
        self._inbox: queue.Queue[tuple[int, bytearray, float, float] | None] = (
            queue.Queue(queue_depth)
        )
        self._error: BaseException | None = None
        self._closed = threading.Event()
        self.bytes_sent = 0
        self.bytes_received = 0
        # The caller's blocked time, for the time account (`utils/account.py`):
        # in `recv` while the frame it got was arriving, in `recv` before that
        # frame had started, and in a send while the outbox was full.
        self.wire_s = 0.0
        self.wait_s = 0.0
        self.send_blocked_s = 0.0

        self._writer = threading.Thread(target=self._write_loop, name="chan-tx", daemon=True)
        self._reader = threading.Thread(target=self._read_loop, name="chan-rx", daemon=True)
        self._writer.start()
        self._reader.start()

    # ───────────────────────── threads ─────────────────────────

    def _fail(self, exc: BaseException) -> None:
        if self._error is None:
            self._error = exc
        self._closed.set()
        # Unblock anyone waiting on either side rather than let them hang.
        for q in (self._inbox, self._outbox):
            with contextlib.suppress(queue.Full):
                q.put_nowait(None)

    def _write_loop(self) -> None:
        try:
            while True:
                item = self._outbox.get()
                if item is None:
                    self._outbox.task_done()
                    return
                kind, parts = item
                try:
                    if self._seal is not None:
                        self.bytes_sent += self._seal.send(self._sock, kind, parts)
                    else:
                        self.bytes_sent += send_parts(self._sock, kind, parts)
                finally:
                    # Marks the item *written*, not merely dequeued. drain()
                    # depends on the difference.
                    self._outbox.task_done()
        except BaseException as exc:  # noqa: BLE001 - surfaced on the next call
            self._fail(exc)

    def _read_loop(self) -> None:
        try:
            began = [0.0]

            def stamp() -> None:
                began[0] = time.perf_counter()

            limit = self._max_frame + (TAG_BYTES if self._seal is not None else 0)
            while not self._closed.is_set():
                kind, payload = recv_frame(self._sock, limit, on_header=stamp)
                self.bytes_received += len(payload) + HEADER_BYTES
                if self._seal is not None:
                    kind, payload = self._seal.open(kind, payload)
                self._inbox.put((kind, payload, began[0], time.perf_counter()))
        except BaseException as exc:  # noqa: BLE001 - surfaced on the next call
            self._fail(exc)

    def _check(self) -> None:
        if self._error is not None:
            raise ChannelClosed(f"channel failed: {self._error!r}") from self._error

    # ───────────────────────── sending ─────────────────────────

    def send_tensor(self, tensor: Any, name: str = "t") -> None:
        """Hand a tensor to the writer thread. Returns before it is on the wire.

        Encoding happens here rather than on the writer thread so the caller's
        tensor is copied out of GPU memory before it can be freed or mutated by
        the next step.
        """
        self.send_tensors({name: tensor})

    def send_tensors(self, tensors: dict[str, Any]) -> None:
        """Several named tensors in one frame.

        One frame rather than several because the pipeline's ordering is the
        queue's: two sends are two messages a peer must read in the right order,
        and a frame that carries both cannot be split by a partial read or
        reassembled wrongly. It is also what makes the labels free - `batch x
        seq` int64 rides in the same header as a megabyte of activation.
        """
        self._check()
        self._put((KIND_RAW, encode_raw(tensors)))

    def send_json(self, obj: Any) -> None:
        self._check()
        self._put((KIND_JSON, [json.dumps(obj).encode()]))

    def _put(self, item: tuple[int, list[Any]]) -> None:
        began = time.perf_counter()
        while True:
            try:
                self._outbox.put(item, timeout=0.5)
                self.send_blocked_s += time.perf_counter() - began
                return
            except queue.Full:
                self._check()

    # ──────────────────────── receiving ────────────────────────

    def recv(self) -> tuple[int, Any]:
        """Block until the next message arrives. Returns `(kind, value)`.

        Deliberately does **not** check for a failure first. A peer that sends
        its final message and hangs up is the normal end of a run, and the
        reader records that EOF as an error; checking it up front would throw
        away messages that were already received and are sitting in the inbox.
        Buffered data comes first, and the failure surfaces only once there is
        genuinely nothing left. The end-of-stream marker is queued behind the
        real messages, so ordering does the rest.
        """
        began = time.perf_counter()
        while True:
            try:
                item = self._inbox.get(timeout=0.5)
            except queue.Empty:
                self._check()
                continue
            if item is None:
                self._check()
                raise ChannelClosed("channel closed while waiting for a message")
            kind, payload, first, whole = item
            # Of the time blocked here, the part that overlaps the frame's own
            # arrival is the wire; the rest is a peer that had not sent yet.
            now = time.perf_counter()
            arriving = max(0.0, min(now, whole) - max(began, first))
            self.wire_s += arriving
            self.wait_s += (now - began) - arriving
            return kind, decode_payload(kind, payload)

    def recv_tensor(self, name: str = "t") -> Any:
        return self.recv_tensors(name)[name]

    def recv_tensors(self, *require: str) -> dict[str, Any]:
        """Every tensor in the next frame, checked for the names asked for."""
        kind, value = self.recv()
        if not is_tensors(kind):
            raise WireError(f"expected a tensor frame, got kind {kind}")
        missing = [n for n in require if n not in value]
        if missing:
            raise WireError(f"frame has {sorted(value)}, missing {missing}")
        out: dict[str, Any] = value
        return out

    # ───────────────────────── lifecycle ─────────────────────────

    def drain(self, timeout: float = 60.0) -> None:
        """Wait until everything queued has actually reached the socket.

        An empty outbox is not the same as a flushed one: the writer dequeues an
        item before it writes it. Waiting on the queue's unfinished-task count
        is what actually means "written", and getting that wrong lost the final
        message of a run.
        """
        done = threading.Event()

        def wait() -> None:
            self._outbox.join()
            done.set()

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        waiter.join(timeout)
        self._check()

    def close(self, linger: float = 1.0) -> None:
        """Shut the channel down. Never raises.

        `linger` is how long to wait for the peer's own FIN after half-closing,
        so a final message is not cut off. It is short because closing must not
        stall a run: the peer either reads promptly or has already gone.

        Closing is cleanup, and by the time it runs the peer has very often
        already gone: whichever side closes first makes the other's reader see a
        clean EOF. Re-raising that here would turn an ordinary shutdown into a
        failure in every caller's `finally`. Real errors are still surfaced, but
        by `send` and `recv`, which are the calls that can act on them.
        """
        with contextlib.suppress(WireError, OSError):
            self.drain(timeout=linger + 9.0)
        self._closed.set()
        with contextlib.suppress(queue.Full):
            self._outbox.put_nowait(None)
        self._writer.join(timeout=linger + 2.0)
        # SHUT_WR, never SHUT_RDWR. Tearing down the read side leaves anything
        # still in the receive queue unread, and Linux answers that with an RST,
        # which discards data the peer has not consumed yet. A half-close sends
        # FIN after the queued bytes, so the peer reads the last message and
        # then sees a clean end of stream.
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_WR)
        # Wait for the peer's own FIN so the last frame is not cut off.
        self._reader.join(timeout=linger)
        self._sock.close()

    def __enter__(self) -> Channel:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
