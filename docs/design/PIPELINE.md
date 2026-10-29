# Microbatching and 1F1B scheduling

Spike 6 ran one microbatch in flight, so the two stages took turns and nothing overlapped.
This is what makes the overlap real: while stage 0 computes microbatch `k+1`, stage 1 computes `k`,
and the activation for `k+1` crosses the wire while both are busy.

Three pieces, each testable on its own:

| | |
|---|---|
| `daemon/pipeline/schedule.py` | which microbatch a stage touches and when. Pure ordering, no tensors |
| `daemon/net/channel.py` | duplex framed I/O on background threads, so compute never blocks on the network |
| `scripts/spikes/spike6_distributed_lora.py` | drives both against real weights |

## What microbatching buys, and what 1F1B buys

These are different things and conflating them is the usual mistake.

**Bubble** is `(p-1)/(m+p-1)`. On two stages, `m=1` is 50% idle and `m=4` is 20%.
That gain comes from microbatching. **1F1B does not improve it**: GPipe has the same makespan.

**Memory** is where 1F1B earns its place, and here it is the binding constraint.
GPipe holds all `m` activations on every stage until its backward sweep starts, so raising `m` to
cut the bubble costs memory linearly.
1F1B holds at most `p - i` on stage `i`, independent of `m`.
On a 6 GB laptop that is the difference between being able to raise `m` and not.

```
p=2, m=4
  stage 0:  F0 F1 B0 F2 B1 F3 B2 B3     peak in flight 2
  stage 1:  F0 B0 F1 B1 F2 B2 F3 B3     peak in flight 1
```

Stage 0 warms up with `p - 1 - i` forwards, which is the single extra forward that creates the
overlap. The last stage never warms up, because it computes the loss itself and can start backward
on microbatch 0 immediately.

## Measured: the memory model is exactly right

24 steps, SmolLM2-135M cut at layer 15, microbatch of 2 x 256 tokens.

| | m=1 | m=4 | predicted peak in flight |
|---|---|---|---|
| Stage A VRAM | 691.4 MB | 1023.6 MB | 1 -> 2 |
| Stage B VRAM | 984.5 MB | 985.4 MB | 1 -> 1 |

Stage A pays **+332 MB** for its second in-flight microbatch. Stage B pays **+0.9 MB**, because its
peak stays at one no matter how large `m` is.
That asymmetry is the whole prediction of 1F1B, and it holds on real hardware.

Losses match a single-process run to `0.000e+00`.

### The in-flight cost is the graph, not the boundary tensor

+332 MB for one extra microbatch, against a boundary activation of **1.18 MB**. A factor of 280.

What a stage holds between a forward and its backward is the entire autograd graph for its layers,
not the tensor it sent. Sizing `m` off the boundary tensor would be wrong by more than two orders
of magnitude, and would fail at the allocator rather than in planning.
`activation_bytes_in_flight()` therefore takes the per-microbatch *graph* size.

## No speedup was measured, and the reason matters

Both stages ran on **one GPU** over loopback, because the second machine's runtime was unavailable.
Two stages sharing a card cannot overlap: they contend for the same SMs.
The `m=4` run took 57.1 s against 46.6 s for the single-process equivalent, which is the cost of
microbatching without any of its benefit.

**Overlap needs two machines**, and that measurement is still outstanding.
What is established is correctness and the memory model, which are the parts that would have made
the timing meaningless if they were wrong.

## Two bugs the tests now hold down

Both were in shutdown, and both cost a completed 24-step run.

**A blocking send deadlocks under 1F1B.** Stage 0 sends activation `k+1` before reading gradient
`k`, and stage 1 sends gradient `k` before reading activation `k+1`. With megabyte frames both end
up inside `sendall` with nobody draining, and the run hangs with no error on either side.
`schedule.simulate()` cannot see this: it assumes a message handed to the transport is delivered.
It is a transport property, which is why `Channel` exists and why its first test is the deadlock
itself.

**`recv()` checked for failure before draining its inbox.** A peer that sends its final results and
hangs up is the normal end of a run, and the reader records that EOF as an error. Checking it first
threw away messages that had already arrived and were sitting in the queue, so a run that trained
correctly for 24 steps died on its last message. Buffered data now comes first and the failure
surfaces only when there is genuinely nothing left.

Two smaller ones alongside: `drain()` treated an empty queue as a flushed one, when the writer
dequeues an item before writing it; and `close()` used `SHUT_RDWR`, which tears down the read side
and lets Linux answer unread data with an RST that discards what the peer has not consumed.
It is a half-close now.

## Bounded on purpose

The outbox is a small bounded queue. An unbounded one would let a fast stage queue every microbatch
it has, turning a bandwidth shortfall into memory growth that only surfaces later as an allocator
failure. Blocking on a full queue is backpressure, and a pipeline is meant to feel it.

## What is left

- **Overlap on two machines**, which is the point of the exercise and needs both nodes up.
- **More than two stages.** The schedule and simulation already handle any `p`; only the runner
  assumes two.
- **Uneven stage cost.** The bubble formula assumes every stage takes the same time. Real peers do
  not, and the slowest one sets the rate.
