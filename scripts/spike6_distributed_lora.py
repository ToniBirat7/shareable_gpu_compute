#!/usr/bin/env python3
"""Spike 6: distributed LoRA fine-tuning across two machines, on real weights.

Spike 5 proved a split forward and backward are exact on one device. This runs
the same model split across two laptops on the same Wi-Fi, each holding half the
layers on its own GPU, training LoRA adapters over a frozen base (D2).

    node A (submitter)   embedding + layers [0:k)      holds the data
    node B               layers [k:N) + norm + head    computes the loss

Per step, exactly two tensors cross the wire:

    A -> B   the activation at the cut
    B -> A   the gradient of the loss with respect to that activation

Labels never travel. Both sides derive the identical batch from a shared seed,
so B can score what A never sent it. That is a property of the design worth
keeping: under D12 the submitter's raw data stays on the submitter.

The check that matters is `--role solo`, which runs both halves in one process
and writes a reference loss curve. A distributed run has to reproduce it. A
pipeline that trains but does not match is worse than one that fails, because
nothing downstream would notice.

Usage:
    # reference, one machine
    python scripts/spike6_distributed_lora.py --role solo

    # two machines, B first
    python scripts/spike6_distributed_lora.py --role b
    python scripts/spike6_distributed_lora.py --role a --peer 192.168.10.22
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from daemon.models.boundary import (  # noqa: E402
    boundary_kwargs,
    find_decoder_layers,
    run_epilogue,
    run_layers,
)
from daemon.net.wire import recv_message, recv_tensor, send_json, send_tensor  # noqa: E402

PORT = 47600  # verified open both ways by the scoped ufw rules from Spike 1
SEED = 1234
BATCH, SEQ = 2, 256
LORA_RANK = 8
LORA_ALPHA = 16
LORA_TARGETS = ("q_proj", "v_proj")
STEPS = 24
LR = 1e-3
CONNECT_TIMEOUT_S = 30

# Repetitive on purpose. A pretrained model already scores real text well, so a
# corpus it can memorise gives a loss curve that moves far enough to compare
# between two runs. Spike 4 was invalidated by an unlearnable task; the guard
# against repeating that is the solo baseline, not the choice of text.
CORPUS = (
    "The department pools idle GPUs so students can fine-tune models no single "
    "laptop can hold. Lab machines anchor every group. Student laptops join and "
    "leave. The scheduler splits the model at layer boundaries, never below. "
)


# ──────────────────────────── LoRA ────────────────────────────


class LoRALinear(nn.Module):
    """A frozen base projection plus a trainable low-rank update.

    Hand-rolled rather than peft, for two reasons. It keeps the adapter the only
    trainable state, which is exactly the Petals ownership split D2 asks for, and
    it makes initialisation reproducible per layer index. That second point is
    what lets a split run match a solo run: node B initialises layer 20's adapter
    with no knowledge of layers 0 to 19, so the seed cannot come from a global
    RNG whose stream depends on how many layers came before.
    """

    def __init__(self, base: nn.Linear, layer_idx: int, name: str, rank: int, alpha: int):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        # Not hash(name): PYTHONHASHSEED is randomised per process, so the two
        # nodes would seed the same adapter differently and no distributed run
        # could ever reproduce the solo baseline.
        slot = LORA_TARGETS.index(name)
        g = torch.Generator(device="cpu").manual_seed(SEED + 1000 * layer_idx + slot)
        a = torch.empty(rank, base.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
        self.lora_a = nn.Parameter(a)
        # B starts at zero, so the adapted model begins identical to the base.
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def apply_lora(layers, indices) -> list[nn.Parameter]:
    """Wrap the target projections of the given layers. Returns the trainables."""
    trainable: list[nn.Parameter] = []
    for idx in indices:
        attn = layers[idx].self_attn
        for name in LORA_TARGETS:
            base = getattr(attn, name)
            wrapped = LoRALinear(base, idx, name, LORA_RANK, LORA_ALPHA).to(base.weight.device)
            setattr(attn, name, wrapped)
            trainable.extend([wrapped.lora_a, wrapped.lora_b])
    return trainable


# ──────────────────────────── data ────────────────────────────


def fixed_batches(model_dir: Path, steps: int):
    """Both nodes build the identical batches, so labels never cross the wire."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(CORPUS * 64, return_tensors="pt").input_ids[0]
    need = steps * BATCH * (SEQ + 1)
    if ids.numel() < need:
        ids = ids.repeat(need // ids.numel() + 1)
    ids = ids[:need].view(steps, BATCH, SEQ + 1)
    return [(ids[s, :, :-1].contiguous(), ids[s, :, 1:].contiguous()) for s in range(steps)]


def load_stage(model_dir: Path, device, keep: str, split_at: int):
    """Load the model and keep only this node's half resident on the GPU."""
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model.eval()
    _, layers = find_decoder_layers(model)
    n = len(layers)

    if keep == "all":
        own = list(range(n))
    elif keep == "a":
        own = list(range(0, split_at))
    else:
        own = list(range(split_at, n))

    # Everything this node does not own is dropped before anything reaches the
    # GPU, so residency reflects the split rather than the whole model.
    for i in range(n):
        if i not in own:
            layers[i] = nn.Identity()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, layers, own, n


def report_mem(tag: str, device) -> float:
    if device.type != "cuda":
        return 0.0
    mb = torch.cuda.max_memory_allocated() / 1e6
    print(f"  {tag} peak VRAM {mb:.1f} MB", flush=True)
    return mb


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )


# ──────────────────────────── roles ────────────────────────────


def role_solo(args, device, model_dir: Path) -> dict:
    """Both halves in one process: the reference a distributed run must match."""
    model, layers, own, n = load_stage(model_dir, device, "all", args.split_at)
    trainable = apply_lora(layers, range(n))
    opt = torch.optim.AdamW(trainable, lr=LR)
    batches = fixed_batches(model_dir, args.steps)
    print(f"SOLO  {n} layers, cut at {args.split_at}, "
          f"{sum(p.numel() for p in trainable) / 1e3:.1f}K trainable params", flush=True)

    losses, t0 = [], time.perf_counter()
    for step, (ids, labels) in enumerate(batches):
        ids, labels = ids.to(device), labels.to(device)
        hidden = model.model.embed_tokens(ids)
        kwargs, _ = boundary_kwargs(model, hidden)
        hidden = run_layers(layers, hidden, kwargs, 0, args.split_at)
        # Cut and rejoin exactly where the network would, so the graphs match.
        cut = hidden.detach().requires_grad_(True)
        kwargs_b, _ = boundary_kwargs(model, cut)
        out = run_layers(layers, cut, kwargs_b, args.split_at, n)
        loss = loss_fn(run_epilogue(model, out), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        hidden.backward(cut.grad)
        opt.step()
        losses.append(loss.item())
        if step % 4 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}  loss {loss.item():.6f}", flush=True)
    wall = time.perf_counter() - t0
    peak = report_mem("solo", device)
    return {"role": "solo", "losses": losses, "wall_s": wall,
            "steps": args.steps, "peak_vram_mb": peak}


def warmup(model, layers, args, n, device, role: str) -> None:
    """Run one tiny forward before the peer is waiting on us.

    The first CUDA op in a process pays for context setup and for cuBLAS and
    cuDNN being paged in, which on a slow disk is tens of seconds. Paying that
    inside step 0, with a peer already blocked on a read, makes a cold start
    look exactly like a network fault. It did.
    """
    with torch.no_grad():
        if role == "a":
            ids = torch.zeros(1, 8, dtype=torch.long, device=device)
            hidden = model.model.embed_tokens(ids)
            kwargs, _ = boundary_kwargs(model, hidden)
            run_layers(layers, hidden, kwargs, 0, args.split_at)
        else:
            hidden = torch.zeros(1, 8, model.config.hidden_size, device=device)
            kwargs, _ = boundary_kwargs(model, hidden)
            run_epilogue(model, run_layers(layers, hidden, kwargs, args.split_at, n))
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def establish(args, who: str) -> socket.socket:
    """Return the connected socket, whichever end this process is.

    Which half of the model a node holds and which end of the TCP connection it
    is are separate questions, and conflating them cost a run: node B was
    listening on a port its own firewall dropped, while node A's inbound was
    open the whole time.

    The general rule this exposes is D16's, arrived at from the other side. A
    volunteer laptop sits behind a firewall nobody administers, so it should
    dial out; the Tier 1 lab machine is the one with a stable address and rules
    someone can change, so it should answer. Petals and DERP land in the same
    place. `--listen` therefore belongs to whichever node is the anchor, not to
    a fixed stage.
    """
    if args.listen:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", args.port))
        srv.listen(1)
        print(f"{who} listening on :{args.port}", flush=True)
        conn, addr = srv.accept()
        srv.close()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"  peer connected from {addr[0]}", flush=True)
        return conn
    conn = _connect(args.peer, args.port)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"  connected to {args.peer}:{args.port}", flush=True)
    return conn


def role_b(args, device, model_dir: Path) -> dict:
    """Owns layers [split_at, N), the norm and the head. Computes the loss."""
    model, layers, own, n = load_stage(model_dir, device, "b", args.split_at)
    trainable = apply_lora(layers, own)
    opt = torch.optim.AdamW(trainable, lr=LR)
    batches = fixed_batches(model_dir, args.steps)

    print(f"STAGE B  layers[{args.split_at}:{n}] + norm + head, "
          f"{sum(p.numel() for p in trainable) / 1e3:.1f}K trainable params", flush=True)
    warmup(model, layers, args, n, device, "b")
    conn = establish(args, "STAGE B")

    losses, up, down, t0 = [], 0, 0, time.perf_counter()
    for step, (_, labels) in enumerate(batches):
        labels = labels.to(device)
        payload, nbytes = recv_tensor(conn)
        up += nbytes
        # The activation arrives as a leaf. requires_grad_ makes autograd deposit
        # dL/d(activation) into .grad, which is precisely what A needs back.
        cut = payload.to(device).requires_grad_(True)
        kwargs, _ = boundary_kwargs(model, cut)
        out = run_layers(layers, cut, kwargs, args.split_at, n)
        loss = loss_fn(run_epilogue(model, out), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        down += send_tensor(conn, cut.grad)
        opt.step()
        losses.append(loss.item())
        if step % 4 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}  loss {loss.item():.6f}", flush=True)
    wall = time.perf_counter() - t0
    send_json(conn, {"done": True, "losses": losses})
    conn.close()
    peak = report_mem("stage B", device)
    return {"role": "b", "losses": losses, "wall_s": wall, "steps": args.steps,
            "bytes_in": up, "bytes_out": down, "peak_vram_mb": peak}


def _connect(peer: str, port: int) -> socket.socket:
    """Connect to stage B, and explain it properly when that fails.

    Spike 1 spent real time on a failure that looked like AP isolation and was
    two host firewalls. The distinguishing test is cheap and worth doing here
    rather than in a person's head: **client isolation drops layer 2**, so if
    ping answers and the port does not, the AP is fine and a firewall is not.
    """
    try:
        sock = socket.create_connection((peer, port), timeout=CONNECT_TIMEOUT_S)
        # create_connection's timeout persists on the socket and would then
        # apply to every recv. It is a connect deadline, not a data one: the
        # first step on a cold machine can take far longer than any sane
        # connect timeout while CUDA loads cuBLAS and cuDNN, and inheriting it
        # here killed a run that was working. Detecting a dead peer is D13's
        # phi-accrual detector's job, not an accident of how we dialled.
        sock.settimeout(None)
        return sock
    except (TimeoutError, OSError) as exc:
        reachable = subprocess.run(
            ["ping", "-c", "2", "-W", "2", peer],
            capture_output=True, check=False,
        ).returncode == 0
        print(f"\ncannot reach {peer}:{port}  ({type(exc).__name__}: {exc})", flush=True)
        if reachable:
            me = _my_address_towards(peer)
            print(
                f"  {peer} answers ping, so the network path is fine and the AP is not\n"
                f"  isolating clients. A listening port that still times out is a firewall\n"
                f"  on {peer}. On that machine:\n\n"
                f"      sudo ufw allow from {me} to any port {port} proto tcp\n\n"
                f"  Scoped to this host on purpose: it is a laptop on a shared network,\n"
                f"  and `ufw allow {port}/tcp` would open it to everyone on the subnet.",
                flush=True,
            )
        else:
            print(
                f"  {peer} does not answer ping either, so this is not a port problem.\n"
                f"  Check both machines are on the same network and that the address is\n"
                f"  current; DHCP leases move.",
                flush=True,
            )
        raise SystemExit(1) from exc


def _my_address_towards(peer: str) -> str:
    """The source address the kernel would actually use to reach `peer`."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((peer, 9))  # UDP connect sends nothing; it just picks a route
        return str(probe.getsockname()[0])
    except OSError:
        return "<this machine>"
    finally:
        probe.close()


def role_a(args, device, model_dir: Path) -> dict:
    """Owns the embedding and layers [0, split_at). Holds the data."""
    model, layers, own, n = load_stage(model_dir, device, "a", args.split_at)
    trainable = apply_lora(layers, own)
    opt = torch.optim.AdamW(trainable, lr=LR)
    batches = fixed_batches(model_dir, args.steps)

    print(f"STAGE A  embedding + layers[0:{args.split_at}], "
          f"{sum(p.numel() for p in trainable) / 1e3:.1f}K trainable params", flush=True)
    warmup(model, layers, args, n, device, "a")
    sock = establish(args, "STAGE A")

    sent = recvd = 0
    step_times: list[float] = []
    t0 = time.perf_counter()
    for step, (ids, _) in enumerate(batches):
        ts = time.perf_counter()
        ids = ids.to(device)
        hidden = model.model.embed_tokens(ids)
        kwargs, _ = boundary_kwargs(model, hidden)
        hidden = run_layers(layers, hidden, kwargs, 0, args.split_at)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sent += send_tensor(sock, hidden)
        grad, nbytes = recv_tensor(sock)
        recvd += nbytes
        opt.zero_grad(set_to_none=True)
        hidden.backward(grad.to(device))
        opt.step()
        step_times.append(time.perf_counter() - ts)
        if step % 4 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}  {step_times[-1] * 1000:.0f} ms", flush=True)
    wall = time.perf_counter() - t0
    _, tail, _ = recv_message(sock)
    sock.close()
    peak = report_mem("stage A", device)
    return {"role": "a", "losses": tail["losses"], "wall_s": wall, "steps": args.steps,
            "bytes_out": sent, "bytes_in": recvd, "peak_vram_mb": peak,
            "step_times_s": step_times}


# ──────────────────────────── main ────────────────────────────


def default_model_dir() -> Path:
    env = os.environ.get("DSCP_MODEL_DIR")
    if env:
        return Path(env)
    for c in (Path.home() / "dscp/models/SmolLM2-135M",
              Path("/run/media/tonibirat/TOSHIBA_EXT/dscp/models/SmolLM2-135M")):
        if (c / "config.json").exists():
            return c
    return Path.home() / "dscp/models/SmolLM2-135M"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("solo", "a", "b"), required=True)
    ap.add_argument("--peer", default=None, help="the other node's address, if this one dials")
    ap.add_argument("--listen", action="store_true",
                    help="answer instead of dial. Belongs to whichever node has a stable "
                         "address and administrable firewall rules, which is the Tier 1 "
                         "anchor, not a fixed stage.")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--split-at", type=int, default=15)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--model", default=None)
    ap.add_argument("--compare", default=None, help="a solo result JSON to check against")
    ap.add_argument("--device", default=None, choices=("cuda", "cpu"),
                    help="force a device; the protocol is device-independent, so a CPU "
                         "run validates correctness while the GPU is busy")
    args = ap.parse_args()

    if args.role != "solo" and not args.listen and not args.peer:
        raise SystemExit("a networked role needs either --listen or --peer <address>")

    model_dir = Path(args.model) if args.model else default_model_dir()
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"no model at {model_dir}; set DSCP_MODEL_DIR or pass --model")

    import transformers

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        print(f"{torch.cuda.get_device_name(0)}  torch {torch.__version__}  "
              f"transformers {transformers.__version__}", flush=True)
    else:
        print(f"CPU  torch {torch.__version__}  transformers {transformers.__version__}",
              flush=True)

    result = {"solo": role_solo, "a": role_a, "b": role_b}[args.role](args, device, model_dir)
    result.update({
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "split_at": args.split_at,
        "batch": BATCH, "seq": SEQ, "lora_rank": LORA_RANK, "lr": LR,
    })

    losses = result["losses"]
    print(f"\n  loss {losses[0]:.6f} -> {losses[-1]:.6f} "
          f"over {len(losses)} steps in {result['wall_s']:.1f} s", flush=True)
    if "bytes_out" in result:
        per = (result["bytes_out"] + result["bytes_in"]) / len(losses)
        print(f"  {per / 1e6:.2f} MB per step across the wire "
              f"({result['bytes_out'] / 1e6:.1f} up, {result['bytes_in'] / 1e6:.1f} down)",
              flush=True)

    ok = losses[-1] < losses[0]
    print(f"  [{'PASS' if ok else 'FAIL'}] loss decreased", flush=True)

    if args.compare:
        ref = json.loads(Path(args.compare).read_text())["losses"]
        n = min(len(ref), len(losses))
        worst = max(abs(a - b) for a, b in zip(ref[:n], losses[:n], strict=False))
        rel = worst / max(abs(ref[0]), 1e-9)
        # Two different GPUs run different kernel schedules, so this is a
        # tolerance rather than an equality. That is what D14 exists for.
        agree = rel < 1e-3
        print(f"  [{'PASS' if agree else 'FAIL'}] matches {args.compare}: "
              f"max |diff| {worst:.3e} ({rel:.2e} relative)", flush=True)
        result["max_abs_diff_vs_reference"] = worst
        ok = ok and agree

    out = REPO / f"spike6-result-{args.role}-{device.type}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"  wrote {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(line_buffering=True)
    raise SystemExit(main())
