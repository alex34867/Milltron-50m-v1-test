"""Build a memory-focused SFT dataset with fresh names and longer contexts.

Usage:
    python -m chatlm.build_memory_data \
        --config configs/milltron-50m-v1-test.json \
        --out data/memory_sft --seq-len 384
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

from .build_data import pack_blocks
from .config import load_config, save_json
from .memory_tasks import (
    HELDOUT_NAMES,
    HELDOUT_VALUES,
    PREFERENCE_POOLS,
    build_name_pool,
    build_random_name_pool,
    build_random_word_pool,
    generate_copy_examples,
    generate_memory_examples,
)
from .synthetic import DIVERSE_NAMES, FOCUS_BUCKET_WEIGHTS, generate_examples
from .tokenizer import MilltronTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milltron-50m-v1-test.json")
    parser.add_argument("--out", default="data/memory_sft")
    parser.add_argument("--tokenizer-from", default="data/processed/tokenizer.json")
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--memory-train", type=int, default=24000)
    parser.add_argument("--memory-valid", type=int, default=1200)
    parser.add_argument("--replay-train", type=int, default=6000)
    parser.add_argument("--replay-valid", type=int, default=300)
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument(
        "--curriculum", choices=["memory", "copy"], default="memory",
        help="'copy' uses unpredictable random strings to force context copying",
    )
    args = parser.parse_args()

    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    tokenizer = MilltronTokenizer.load(args.tokenizer_from)
    if tokenizer.vocab_size != int(cfg["model"]["vocab_size"]):
        raise SystemExit("tokenizer vocabulary does not match the model config")
    tokenizer.save(out / "tokenizer.json")

    print(f"[memory] building fresh pools ({args.curriculum}) ...", flush=True)
    if args.curriculum == "copy":
        train_names = build_random_name_pool(36000, seed=args.seed + 1)
        valid_names = build_random_name_pool(
            4000, seed=args.seed + 2, excluded=HELDOUT_NAMES | frozenset(train_names)
        )
        train_words = build_random_word_pool(16000, seed=args.seed + 3)
        valid_words = build_random_word_pool(
            3000, seed=args.seed + 4, excluded=HELDOUT_VALUES | frozenset(train_words)
        )
        natural_names = [
            n for n in DIVERSE_NAMES
            if n not in HELDOUT_NAMES and n not in {"Milltron", "Lumi"}
        ]
        print(
            f"[memory] random name pools {len(train_names)}/{len(valid_names)}, "
            f"word pools {len(train_words)}/{len(valid_words)}",
            flush=True,
        )
        print(f"[memory] generating {args.memory_train:,} copy training dialogues ...", flush=True)
        memory_train = generate_copy_examples(
            args.memory_train,
            seed=args.seed + 10,
            names=train_names,
            words=train_words,
            natural_names=natural_names,
            natural_pools=PREFERENCE_POOLS,
        )
        print(f"[memory] generating {args.memory_valid:,} copy validation dialogues ...", flush=True)
        memory_valid = generate_copy_examples(
            args.memory_valid,
            seed=args.seed + 11,
            names=valid_names,
            words=valid_words,
            natural_names=natural_names,
            natural_pools=PREFERENCE_POOLS,
        )
    else:
        train_names = build_name_pool(30000, seed=args.seed + 1)
        valid_names = build_name_pool(
            4000, seed=args.seed + 2, excluded=HELDOUT_NAMES | frozenset(train_names)
        )
        print(f"[memory] train name pool {len(train_names)}, valid {len(valid_names)}", flush=True)
        print(f"[memory] generating {args.memory_train:,} memory training dialogues ...", flush=True)
        memory_train = generate_memory_examples(
            args.memory_train, seed=args.seed + 10, names=train_names
        )
        print(f"[memory] generating {args.memory_valid:,} memory validation dialogues ...", flush=True)
        memory_valid = generate_memory_examples(
            args.memory_valid, seed=args.seed + 11, names=valid_names
        )

    # Replay keeps ordinary conversation behaviour and the Milltron identity.
    replay_train = generate_examples(
        args.replay_train,
        seed=args.seed + 20,
        bucket_weights=FOCUS_BUCKET_WEIGHTS,
        profile_name="focus-replay",
    )
    replay_valid = generate_examples(
        args.replay_valid,
        seed=args.seed + 21,
        bucket_weights=FOCUS_BUCKET_WEIGHTS,
        profile_name="focus-replay",
    )
    train_examples = memory_train + replay_train
    valid_examples = memory_valid + replay_valid

    random.Random(args.seed + 30).shuffle(valid_examples)
    with open(out / "valid_examples.jsonl", "w", encoding="utf-8") as f:
        for ex in valid_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    preview = list(train_examples)
    random.Random(args.seed + 31).shuffle(preview)
    with open(out / "train_examples_preview.jsonl", "w", encoding="utf-8") as f:
        for ex in preview[:300]:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"[memory] packing {len(train_examples):,} training examples at seq_len={args.seq_len} ...", flush=True)
    train_payload, train_stats = pack_blocks(
        train_examples,
        tokenizer,
        args.seq_len,
        tokenizer.pad_id,
        seed=args.seed + 40,
        shuffle=True,
    )
    torch.save(train_payload, out / "train.pt")
    print(f"[memory] packing {len(valid_examples):,} validation examples ...", flush=True)
    valid_payload, valid_stats = pack_blocks(
        valid_examples,
        tokenizer,
        args.seq_len,
        tokenizer.pad_id,
        seed=args.seed + 41,
        shuffle=True,
    )
    torch.save(valid_payload, out / "valid.pt")

    kind_counts = Counter(ex.get("kind", ex.get("source", "")) for ex in memory_train)
    stats = {
        "seq_len": args.seq_len,
        "vocab_size": tokenizer.vocab_size,
        "seed": args.seed,
        "curriculum": args.curriculum,
        "memory_train_requested": args.memory_train,
        "memory_valid_requested": args.memory_valid,
        "replay_train_requested": args.replay_train,
        "replay_valid_requested": args.replay_valid,
        "memory_kind_counts": dict(kind_counts),
        "train": train_stats,
        "valid": valid_stats,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    save_json(stats, out / "stats.json")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"[memory] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
