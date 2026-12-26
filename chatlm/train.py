"""Train Milltron 50m-v1-test from scratch with PyTorch.

Example:
    python -m chatlm.train --config configs/milltron-50m-v1-test.json \
        --data data/processed --out checkpoints/milltron-50m-v1-test.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig, load_config, save_json
from .model import MilltronForCausalLM
from .tokenizer import MilltronTokenizer


def pick_device(requested: str = "auto") -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step: int, cfg: dict[str, Any]) -> float:
    """Linear warmup followed by cosine decay."""

    base = float(cfg["learning_rate"])
    warmup = int(cfg.get("warmup_steps", 0))
    total = int(cfg["max_steps"])
    min_ratio = float(cfg.get("min_lr_ratio", 0.1))
    if warmup > 0 and step < warmup:
        return base * float(step + 1) / float(warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (min_ratio + (1.0 - min_ratio) * cosine)


def lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross entropy; labels are aligned with input positions."""

    vocab_size = logits.size(-1)
    shifted_logits = logits[:, :-1, :].float().reshape(-1, vocab_size)
    shifted_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(shifted_logits, shifted_labels, ignore_index=-100)


def _batch(data: dict[str, torch.Tensor], indices: Sequence[int], device: torch.device):
    idx = torch.tensor(list(indices), dtype=torch.long)
    return (
        data["input_ids"][idx].long().to(device),
        data["labels"][idx].long().to(device),
    )


def _train_batch_indices(
    n_blocks: int, batch_size: int, step: int, micro_step: int, seed: int
) -> list[int]:
    rng = random.Random(seed + step * 1_000_003 + micro_step * 97_409)
    return rng.sample(range(n_blocks), batch_size)


@torch.inference_mode()
def evaluate(
    model: MilltronForCausalLM,
    valid: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    *,
    max_batches: int | None = None,
    seed: int = 1234,
    amp: bool = True,
) -> dict[str, float]:
    model.eval()
    n_blocks = int(valid["input_ids"].size(0))
    order = random.Random(seed).sample(range(n_blocks), n_blocks)
    if max_batches is not None:
        order = order[: min(n_blocks, max_batches * batch_size)]
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for start in range(0, len(order), batch_size):
        ids, labels = _batch(valid, order[start : start + batch_size], device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp and device.type != "cpu"
        ):
            logits, _ = model(ids)
        shifted_logits = logits[:, :-1, :].float()
        shifted_labels = labels[:, 1:]
        mask = shifted_labels.ne(-100)
        valid_tokens = int(mask.sum().item())
        if valid_tokens == 0:
            continue
        loss_sum += float(
            F.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.size(-1)),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
        )
        predictions = shifted_logits.argmax(dim=-1)
        correct += int(((predictions == shifted_labels) & mask).sum().item())
        token_count += valid_tokens
    model.train()
    if token_count == 0:
        return {"loss": float("nan"), "perplexity": float("nan"), "token_accuracy": 0.0, "tokens": 0}
    loss = loss_sum / token_count
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20.0)),
        "token_accuracy": correct / token_count,
        "tokens": token_count,
    }


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milltron-50m-v1-test.json")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="checkpoints/milltron-50m-v1-test.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-from", default=None,
        help="initialise weights from a checkpoint but start a fresh optimizer/schedule (for fine-tuning)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    args = parser.parse_args()
    if args.resume and args.init_from:
        raise SystemExit("use either --resume or --init-from, not both")

    project_cfg = load_config(args.config)
    model_cfg = ModelConfig.from_dict(project_cfg["model"])
    train_cfg: dict[str, Any] = dict(project_cfg.get("training", {}))
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.eval_interval is not None:
        train_cfg["eval_interval"] = args.eval_interval
    if args.eval_batches is not None:
        train_cfg["eval_batches"] = args.eval_batches
    if args.log_interval is not None:
        train_cfg["log_interval"] = args.log_interval
    if args.save_interval is not None:
        train_cfg["save_interval"] = args.save_interval
    if args.no_amp:
        train_cfg["mixed_precision"] = False
    if args.learning_rate is not None:
        train_cfg["learning_rate"] = args.learning_rate
    if args.warmup_steps is not None:
        train_cfg["warmup_steps"] = args.warmup_steps

    data_dir = Path(args.data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = MilltronTokenizer.load(data_dir / "tokenizer.json")
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise SystemExit(
            f"tokenizer vocab {tokenizer.vocab_size} != model vocab {model_cfg.vocab_size}"
        )
    train_data = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=True)
    valid_data = torch.load(data_dir / "valid.pt", map_location="cpu", weights_only=True)
    data_stats = _load_json(data_dir / "stats.json", {})
    seq_len = int(train_data["seq_len"])
    train_cfg["seq_len"] = seq_len
    # Keep the scheduler's horizon coherent if the saved config did not include
    # a new max_steps.
    train_cfg.setdefault("max_steps", 1000)
    train_cfg.setdefault("batch_size", 8)
    train_cfg.setdefault("grad_accum_steps", 2)
    train_cfg.setdefault("learning_rate", 8e-4)
    train_cfg.setdefault("weight_decay", 0.1)
    train_cfg.setdefault("grad_clip", 1.0)
    train_cfg.setdefault("warmup_steps", 50)
    train_cfg.setdefault("min_lr_ratio", 0.1)
    train_cfg.setdefault("eval_interval", 100)
    train_cfg.setdefault("eval_batches", 16)
    train_cfg.setdefault("log_interval", 10)
    train_cfg.setdefault("save_interval", 200)
    train_cfg.setdefault("seed", 42)
    train_cfg.setdefault("mixed_precision", True)
    torch.manual_seed(int(train_cfg["seed"]))
    random.seed(int(train_cfg["seed"]))

    device = pick_device(args.device)
    if device.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    model = MilltronForCausalLM(model_cfg).to(device)
    n_params = model.num_parameters()
    print(
        f"[setup] {project_cfg.get('name', 'Milltron 50m-v1-test')} | params {n_params:,} | "
        f"device {device} | train blocks {train_data['input_ids'].size(0):,} | "
        f"valid blocks {valid_data['input_ids'].size(0):,} | seq_len {seq_len}",
        flush=True,
    )
    print(f"[setup] parameter summary: {model.parameter_summary()}", flush=True)
    print(f"[setup] training config: {json.dumps(train_cfg, ensure_ascii=False)}", flush=True)
    if args.init_from:
        init_model, init_tok, init_meta = load_checkpoint(args.init_from, device="cpu")
        if init_model.config.to_dict() != model_cfg.to_dict():
            raise SystemExit("--init-from model configuration does not match this config")
        if init_tok.vocab_size != tokenizer.vocab_size:
            raise SystemExit("--init-from tokenizer vocabulary does not match the data tokenizer")
        model.load_state_dict(init_model.state_dict())
        print(
            f"[init] loaded weights from {args.init_from} "
            f"(step {init_meta.get('step')}, val_loss {init_meta.get('val_loss')})",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    amp = bool(train_cfg.get("mixed_precision", True)) and device.type != "cpu"
    history: list[dict[str, Any]] = []
    step = 0
    best_val = float("inf")
    tokens_seen = 0
    stem, suffix = out_path.stem, (out_path.suffix or ".pt")
    best_path = out_path.with_name(f"{stem}.best{suffix}")
    state_path = out_path.with_name(f"{stem}.train{suffix}")
    log_path = out_path.with_name(f"{stem}.log.jsonl")
    history_path = out_path.with_name(f"{stem}.history.json")

    if args.resume:
        if not state_path.exists():
            raise SystemExit(f"no training state at {state_path}; cannot resume")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if torch.is_tensor(value):
                    opt_state[key] = value.to(device)
        step = int(state["step"])
        best_val = float(state.get("best_val", float("inf")))
        tokens_seen = int(state.get("tokens_seen", 0))
        history = list(state.get("history", []))
        print(f"[resume] continuing from step {step:,}", flush=True)

    def metadata(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        meta = {
            "name": project_cfg.get("name", "Milltron 50m-v1-test"),
            "format_version": 1,
            "parameter_count": n_params,
            "training_config": train_cfg,
            "data_stats": data_stats,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            meta.update(extra)
        return meta

    def save_train_state(current_step: int) -> None:
        state = {
            "step": current_step,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "best_val": best_val,
            "tokens_seen": tokens_seen,
            "history": history,
            "train_cfg": train_cfg,
        }
        tmp = state_path.with_suffix(state_path.suffix + ".tmp")
        torch.save(state, tmp)
        tmp.replace(state_path)

    n_train = int(train_data["input_ids"].size(0))
    batch_size = int(train_cfg["batch_size"])
    accum = int(train_cfg["grad_accum_steps"])
    if n_train < batch_size:
        raise SystemExit("training data has fewer blocks than batch_size")
    eval_interval = int(train_cfg["eval_interval"])
    eval_batches = int(train_cfg["eval_batches"])
    log_interval = int(train_cfg["log_interval"])
    save_interval = int(train_cfg["save_interval"])
    max_steps = int(train_cfg["max_steps"])
    grad_clip = float(train_cfg["grad_clip"])
    last_log_time = time.time()
    last_log_tokens = tokens_seen
    log_file = open(log_path, "a" if args.resume else "w", encoding="utf-8")

    def _interrupt_from_signal(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _interrupt_from_signal)

    step_time = 0.0
    try:
        while step < max_steps:
            started = time.time()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            for micro in range(accum):
                indices = _train_batch_indices(n_train, batch_size, step, micro, int(train_cfg["seed"]))
                ids, labels = _batch(train_data, indices, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp,
                ):
                    logits, _ = model(ids)
                loss = lm_loss(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
                (loss / accum).backward()
                running_loss += float(loss.detach().item())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            lr = lr_at(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            step += 1
            tokens_seen += batch_size * accum * seq_len
            step_time += time.time() - started
            train_loss = running_loss / accum

            if step % log_interval == 0 or step == 1:
                now = time.time()
                elapsed = max(now - last_log_time, 1e-6)
                tok_s = (tokens_seen - last_log_tokens) / elapsed
                avg_t = step_time / (log_interval if step > 1 else 1)
                print(
                    f"step {step:5d}/{max_steps} | loss {train_loss:.4f} | "
                    f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_s:,.0f} tok/s | "
                    f"{avg_t:.2f}s/step | elapsed {time.time() - started + 0:.0f}s",
                    flush=True,
                )
                last_log_time = now
                last_log_tokens = tokens_seen
                step_time = 0.0

            if step % eval_interval == 0 or step == max_steps:
                val = evaluate(
                    model,
                    valid_data,
                    batch_size,
                    device,
                    max_batches=eval_batches,
                    seed=int(train_cfg["seed"]) + 777,
                    amp=amp,
                )
                record = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_perplexity": val["perplexity"],
                    "val_token_accuracy": val["token_accuracy"],
                    "learning_rate": lr,
                    "grad_norm": grad_norm,
                    "wall_time_utc": datetime.now(timezone.utc).isoformat(),
                }
                history.append(record)
                save_json(history, history_path)
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                log_file.flush()
                improved = val["loss"] < best_val
                if improved:
                    best_val = val["loss"]
                    save_checkpoint(
                        best_path,
                        model,
                        tokenizer,
                        metadata({
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "val_loss": val["loss"],
                            "is_best": True,
                        }),
                    )
                print(
                    f"[eval] step {step} | val_loss {val['loss']:.4f} | "
                    f"ppl {val['perplexity']:.2f} | tok_acc {val['token_accuracy']:.3%} | "
                    f"{'new best' if improved else 'no improvement'}",
                    flush=True,
                )

            if step % save_interval == 0 or step == max_steps:
                save_train_state(step)
                save_checkpoint(
                    out_path,
                    model,
                    tokenizer,
                    metadata({
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "val_loss": history[-1]["val_loss"] if history else None,
                        "is_best": False,
                    }),
                )
                print(f"[save] step {step} -> {out_path}", flush=True)
    except KeyboardInterrupt:
        print("[interrupt] saving training state and current checkpoint ...", flush=True)
        save_train_state(step)
        save_checkpoint(
            out_path, model, tokenizer,
            metadata({"step": step, "tokens_seen": tokens_seen, "val_loss": history[-1]["val_loss"] if history else None, "is_best": False}),
        )
        print(f"[interrupt] saved at step {step}", flush=True)
    finally:
        log_file.close()

    # Make sure a final user-facing checkpoint exists even if the loop was
    # interrupted before reaching a save interval.
    if step > 0:
        final_val = history[-1]["val_loss"] if history and history[-1]["step"] == step else None
        save_checkpoint(
            out_path,
            model,
            tokenizer,
            metadata({
                "step": step,
                "tokens_seen": tokens_seen,
                "val_loss": final_val,
                "is_best": False,
            }),
        )
        save_train_state(step)
    print(f"[done] final step {step} | best val loss {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
