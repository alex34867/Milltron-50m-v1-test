"""LoRA instruction tuning for the Qwen2.5-0.5B-based Milltron experiment.

This is deliberately separate from the original 50M pure-PyTorch training
stack.  It needs transformers + peft and a local Qwen2.5-0.5B-Instruct
snapshot.  Only the LoRA adapter is trained; the base weights are frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/qwen_sft/train.pt")
    parser.add_argument("--out", default="checkpoints/qwen_lora")
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--bucket-size", type=int, default=64)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def lr_at(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / max(1, args.warmup_steps)
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)


def length_bucketed_batches(data: list[dict], batch_size: int, bucket_size: int, rng: random.Random):
    """Shuffle, then sort nearby examples by length to avoid most padding work."""

    while True:
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for start in range(0, len(indices), bucket_size):
            chunk = indices[start : start + bucket_size]
            chunk.sort(key=lambda i: len(data[i]["input_ids"]))
            for pos in range(0, len(chunk), batch_size):
                yield chunk[pos : pos + batch_size]


def collate(data: list[dict], indices: list[int], pad_id: int) -> dict[str, torch.Tensor]:
    rows = [data[i] for i in indices]
    max_len = max(len(row["input_ids"]) for row in rows)
    input_ids = torch.full((len(rows), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), max_len), -100, dtype=torch.long)
    attention = torch.zeros((len(rows), max_len), dtype=torch.long)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        input_ids[i, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(row["labels"], dtype=torch.long)
        attention[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}


def main() -> None:
    args = parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.jsonl").write_text("", encoding="utf-8")

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    print(
        f"[data] {len(data)} records, {sum(len(x['input_ids']) for x in data):,} tokens, "
        f"max_len={max(len(x['input_ids']) for x in data)}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    print(f"[model] loading {args.base}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.init_adapter:
        print(f"[model] loading adapter {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.to(device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[model] trainable {sum(p.numel() for p in trainable):,} params; "
        f"total {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    batches = length_bucketed_batches(data, args.batch_size, args.bucket_size, rng)
    started = time.time()
    last_time = started
    last_tokens = 0
    tokens_seen = 0
    loss_sum = 0.0
    loss_count = 0
    step_time = 0.0

    for step in range(args.max_steps):
        t0 = time.time()
        indices = next(batches)
        batch = collate(data, indices, pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        tokens_seen += int(batch["attention_mask"].sum().item())
        optimizer.zero_grad(set_to_none=True)
        out_obj = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        loss = out_obj.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}: {loss.item()}")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip).item())
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        loss_sum += float(loss.detach().item())
        loss_count += 1
        step_time += time.time() - t0
        step_no = step + 1
        # Drop the forward graph before the next batch is allocated.  Without
        # this, Python keeps the previous iteration's graph alive during the
        # next forward pass, which slowly exhausts 8 GB unified memory on MPS.
        del out_obj, loss, batch

        if step_no % args.log_every == 0 or step_no == 1:
            now = time.time()
            dt = max(now - last_time, 1e-6)
            tok_s = (tokens_seen - last_tokens) / dt
            record = {
                "step": step_no,
                "loss": loss_sum / loss_count,
                "lr": lr,
                "grad_norm": grad_norm,
                "tok_per_s": tok_s,
                "sec_per_step": step_time / max(1, args.log_every if step_no > 1 else 1),
                "tokens_seen": tokens_seen,
                "elapsed": now - started,
                "mps_allocated_gb": round(torch.mps.current_allocated_memory() / 1e9, 2),
                "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2),
            }
            print(
                f"[step] {step_no}/{args.max_steps} | loss {record['loss']:.4f} | "
                f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_s:.0f} tok/s | "
                f"{record['sec_per_step']:.2f}s/step | {record['elapsed']:.0f}s",
                flush=True,
            )
            with (out / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            last_time = now
            last_tokens = tokens_seen
            loss_sum = 0.0
            loss_count = 0
            step_time = 0.0

        if step_no % args.save_every == 0:
            save_path = out / f"checkpoint-{step_no:04d}"
            model.save_pretrained(save_path)
            print(f"[save] {save_path}", flush=True)
        # The 8 GB M1 can fill up over several variable-length steps; clearing
        # the command-buffer cache frequently keeps long batches from OOMing.
        if step_no % 2 == 0:
            torch.mps.empty_cache()
        if step_no % 10 == 0:
            import gc

            gc.collect()

    final_path = out / "adapter"
    model.save_pretrained(final_path)
    meta = {
        "base": args.base,
        "steps": args.max_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": round(time.time() - started, 1),
        "final_adapter": str(final_path),
    }
    (out / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
