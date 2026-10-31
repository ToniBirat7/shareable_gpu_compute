#!/usr/bin/env python3
"""Regression eval: deterministic 2-group trainer job with DiLoCo sync (D14, D21).

Runs worker/trainer.py across two data-parallel groups on CPU with fixed seed,
exercising the supervisor CLI flags, LoRA adapter attachment, block
recomputation, loss chunking, and DiLoCo outer sync. Asserts that the eval loss
trajectory lands inside the calibrated tolerance band measured from master.

    python3 scripts/ops/regression_eval.py               # run check
    python3 scripts/ops/regression_eval.py --calibrate   # print reference curve
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

# Calibrated golden eval loss checkpoints measured on master on CPU.
# Measured across 5 repeated runs with fixed seed: spread sigma = 0.000000.
# Keys are (group_id, step).
GOLDEN_EVAL_LOSSES: dict[tuple[int, int], float] = {
    (0, 3): 5.51509,
    (1, 3): 5.48638,
    (0, 7): 5.40765,
    (1, 7): 5.39553,
}

# Calibrated tolerance based on D14 (accounting/tolerance.py)
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 5e-3


def run_micro_job(device: str = "cpu") -> list[tuple[int, int, float]]:
    """Runs a 2-group trainer job with DiLoCo outer sync and returns eval losses."""
    import torch
    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tmp = Path(tempfile.mkdtemp(prefix="dscp-reg-eval-"))
    model_dir = tmp / "model"
    model_dir.mkdir()
    data_dir = tmp / "data"
    data_dir.mkdir()

    try:
        cfg = LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=256,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
        )
        cfg.save_pretrained(model_dir)

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tr = trainers.BpeTrainer(vocab_size=256, special_tokens=["<unk>", "<s>", "</s>"])
        tr_text = ["the quick brown fox jumps over the lazy dog in this sample text for testing"]
        tok.train_from_iterator(tr_text, trainer=tr)
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
        )
        fast_tok.save_pretrained(model_dir)

        torch.manual_seed(1234)
        model = LlamaForCausalLM(cfg)
        model.save_pretrained(model_dir)

        corpus_lines = [
            {"text": f"document {i} with some tokens words sample sentence for training and evaluation"}
            for i in range(50)
        ]
        corpus_file = data_dir / "sample.jsonl"
        with open(corpus_file, "w") as f:
            for line in corpus_lines:
                f.write(json.dumps(line) + "\n")

        dataset_spec = json.dumps({"source": "file:sample.jsonl", "fmt": "text"})

        sync_pending: dict[int, tuple[str, str]] = {}
        sync_lock = threading.Lock()

        def handle_sync(group_id: int, outer_step: int, mine_path: str, want_path: str) -> None:
            with sync_lock:
                sync_pending[group_id] = (mine_path, want_path)
                if len(sync_pending) == 2:
                    tensors_0 = load_file(sync_pending[0][0])
                    tensors_1 = load_file(sync_pending[1][0])
                    averaged = {}
                    for k in tensors_0:
                        averaged[k] = (tensors_0[k] + tensors_1[k]) / 2.0
                    for _g, (_m, w) in sync_pending.items():
                        w_path = Path(w)
                        tmp_w = w_path.with_suffix(".tmp")
                        save_file(averaged, str(tmp_w))
                        tmp_w.rename(w_path)
                    sync_pending.clear()

        def run_trainer(group_id: int, res_list: list[tuple[int, int, float]]) -> None:
            repo_dir = str(Path(__file__).resolve().parents[2])
            adapter_path = tmp / f"adapter-{group_id}.safetensors"
            cmd = [
                sys.executable,
                f"{repo_dir}/worker/trainer.py",
                "--job-id",
                f"reg-job-{group_id}",
                "--adapter-out",
                str(adapter_path),
                "--stage-idx",
                "0",
                "--total-stages",
                "1",
                "--model-dir",
                str(model_dir),
                "--layer-start",
                "0",
                "--layer-end",
                "2",
                "--steps",
                "8",
                "--group-id",
                str(group_id),
                "--groups",
                "2",
                "--sync-every",
                "4",
                "--microbatches",
                "1",
                "--batch",
                "2",
                "--seq",
                "32",
                "--mode",
                "lora",
                "--recompute",
                "block",
                "--holds-embedding",
                "--holds-head",
                "--loss-chunk",
                "64",
                "--eval-every",
                "4",
                "--eval-batches",
                "2",
                "--dataset",
                dataset_spec,
                "--dataset-dir",
                str(data_dir),
                "--dtype",
                "float32",
                "--device",
                device,
            ]
            env = dict(os.environ, PYTHONPATH=f"{repo_dir}:{repo_dir}/daemon")
            p = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                cwd=str(tmp),
            )
            assert p.stdout is not None
            for line in iter(p.stdout.readline, ""):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        v = json.loads(line)
                        ev = v.get("event")
                        if ev == "sync":
                            handle_sync(
                                group_id,
                                int(v.get("outer_step", 0)),
                                str(v.get("path", "")),
                                str(v.get("want", "")),
                            )
                        elif ev == "eval":
                            res_list.append((group_id, int(v.get("step", 0)), float(v.get("loss", 0.0))))
                    except Exception:
                        pass
            p.wait()

        results: list[tuple[int, int, float]] = []
        threads = [threading.Thread(target=run_trainer, args=(g, results)) for g in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        return results

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_trajectory(
    losses: list[tuple[int, int, float]],
    golden: dict[tuple[int, int], float],
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> tuple[bool, list[str]]:
    """Verifies that the actual eval loss trajectory matches golden reference."""
    loss_map = {(g, s): loss for g, s, loss in losses}
    logs: list[str] = []
    passed = True

    # Check 1: Loss must decrease from step 3 to step 7 for all groups
    for g in (0, 1):
        l3 = loss_map.get((g, 3))
        l7 = loss_map.get((g, 7))
        if l3 is None or l7 is None:
            passed = False
            logs.append(f"FAIL: group {g} missing eval at step 3 or 7")
            continue
        if l7 >= l3:
            passed = False
            logs.append(f"FAIL: group {g} loss did not decrease ({l3:.5f} -> {l7:.5f})")
        else:
            logs.append(f"PASS: group {g} loss decreased ({l3:.5f} -> {l7:.5f})")

    # Check 2: Compare against golden checkpoints
    for key, ref_loss in sorted(golden.items()):
        g, step = key
        act_loss = loss_map.get(key)
        if act_loss is None:
            passed = False
            logs.append(f"FAIL: missing eval for group {g} step {step}")
            continue
        diff = abs(act_loss - ref_loss)
        allowed = atol + rtol * ref_loss
        ok = diff <= allowed
        verdict = "PASS" if ok else "FAIL"
        if not ok:
            passed = False
        logs.append(
            f"{verdict}: group {g} step {step} actual={act_loss:.5f} golden={ref_loss:.5f} "
            f"diff={diff:.5f} allowed={allowed:.5f}"
        )

    return passed, logs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="compute device (default: cpu)",
    )
    ap.add_argument("--calibrate", action="store_true", help="output golden reference JSON")
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL, help="absolute tolerance")
    ap.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help="relative tolerance")
    args = ap.parse_args()

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Running 2-group trainer regression eval on {device} (torch {torch.__version__})...")
    losses = run_micro_job(device)

    if args.calibrate:
        checkpoints = {f"{g},{s}": val for g, s, val in sorted(losses)}
        print("\nCalibrated golden loss checkpoints:")
        print(json.dumps(checkpoints, indent=2))
        return 0

    passed, logs = check_trajectory(
        losses,
        GOLDEN_EVAL_LOSSES,
        atol=args.atol,
        rtol=args.rtol,
    )
    for line in logs:
        print(f"  {line}")

    if not passed:
        print("\nRegression eval FAILED: training trajectory diverged from reference.")
        return 1

    print("\nRegression eval PASSED: model converges cleanly within tolerance band.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
