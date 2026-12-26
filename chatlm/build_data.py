"""Prepare the English training data, train the BPE tokenizer, and pack blocks.

Examples
--------
    python -m chatlm.build_data \
        --config configs/milltron-50m-v1-test.json \
        --out data/processed \
        --synthetic-train 60000 --synthetic-valid 2000

The resulting ``train.pt`` / ``valid.pt`` contain fixed-length blocks of token
ids and next-token labels (``-100`` marks prompt/padding positions).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import torch

from .chat_format import encode_chat_with_labels, normalize_messages
from .config import load_config, save_json
from .synthetic import (
    DIVERSE_NAMES,
    DIVERSE_PREFERENCE_CATEGORIES,
    FOCUS_BUCKET_WEIGHTS,
    MEMORY_BUCKET_WEIGHTS,
    generate_examples,
)
from .tokenizer import MilltronTokenizer


# ---------------------------------------------------------------------------
# DailyDialog preprocessing
# ---------------------------------------------------------------------------


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
_BAD_UTTERANCE = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.[\w.]+", re.IGNORECASE)
_MATURE_LANGUAGE = re.compile(
    r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|damn\w*|marijuana|cocaine|heroin|"
    r"porn\w*|sex|sexual|rape\w*|suicide\w*)\b",
    re.IGNORECASE,
)


def detokenize_dailydialog(text: str) -> str:
    """Turn DailyDialog's space-separated tokens into normal-looking English."""

    text = text.replace("__eou__", " ").translate(_APOSTROPHES).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*'\s*(?=(?:s|t|re|ve|ll|d|m)\b)", "'", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([$€£])\s+", r"\1", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    # Restore a space when two sentences were joined without one.
    text = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", text)
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _acceptable_utterance(text: str) -> bool:
    if not (2 <= len(text) <= 180):
        return False
    if _BAD_UTTERANCE.search(text):
        return False
    if _MATURE_LANGUAGE.search(text):
        return False
    if len(text.split()) > 40:
        return False
    # DailyDialog is English; discard mostly non-ASCII lines (e.g. stray CJK).
    non_ascii = sum(1 for ch in text if ord(ch) > 127 and ch not in "'\u2019")
    if non_ascii > max(3, len(text) // 12):
        return False
    return True


def build_dailydialog_examples(
    split_dir: str | Path, source: str
) -> list[dict]:
    split_dir = Path(split_dir)
    files = sorted(split_dir.glob("dialogues_*.txt"))
    files = [p for p in files if "act" not in p.name and "emotion" not in p.name]
    if not files:
        raise FileNotFoundError(f"no dialogues_*.txt files in {split_dir}")
    lines = files[0].read_text(encoding="utf-8").splitlines()
    examples: list[dict] = []
    next_id = 0
    for line_no, line in enumerate(lines):
        if not line.strip():
            continue
        raw_utterances = [u for u in line.split("__eou__") if u.strip()]
        utterances = [detokenize_dailydialog(u) for u in raw_utterances]
        utterances = [u for u in utterances if _acceptable_utterance(u)]
        # DailyDialog alternates two speakers.  Use overlapping windows of at
        # most two turns so most rows fit a small training context.
        even = len(utterances) - (len(utterances) % 2)
        if even < 2:
            continue
        for start in range(0, even - 1, 2):
            window = utterances[start : min(start + 4, even)]
            if len(window) < 2:
                continue
            if sum(len(u) for u in window) > 520:
                continue
            messages = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": u}
                for i, u in enumerate(window)
            ]
            examples.append(
                {
                    "id": f"{source}-{next_id:07d}",
                    "source": source,
                    "messages": messages,
                }
            )
            next_id += 1
    return examples


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def pack_blocks(
    examples: Sequence[dict],
    tokenizer: MilltronTokenizer,
    seq_len: int,
    pad_id: int,
    seed: int = 0,
    shuffle: bool = True,
) -> tuple[dict, dict]:
    """Encode examples and pack them into full fixed-length training blocks."""

    order = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(order)

    blocks_ids: list[list[int]] = []
    blocks_labels: list[list[int]] = []
    current_ids: list[int] = []
    current_labels: list[int] = []
    skipped_too_long = 0
    used = 0
    label_tokens = 0
    source_used = Counter()
    source_skipped = Counter()

    def finish_block() -> None:
        nonlocal current_ids, current_labels
        if not current_ids:
            return
        padding = seq_len - len(current_ids)
        blocks_ids.append(current_ids + [pad_id] * padding)
        blocks_labels.append(current_labels + [-100] * padding)
        current_ids = []
        current_labels = []

    total_chars = 0
    for index in order:
        example = examples[index]
        messages = normalize_messages(example["messages"])
        ids, labels = encode_chat_with_labels(tokenizer, messages)
        if not ids or not any(x != -100 for x in labels):
            source_skipped[example["source"]] += 1
            continue
        if len(ids) > seq_len:
            skipped_too_long += 1
            source_skipped[example["source"]] += 1
            continue
        if len(current_ids) + len(ids) > seq_len:
            finish_block()
        current_ids.extend(ids)
        current_labels.extend(labels)
        used += 1
        label_tokens += sum(1 for x in labels if x != -100)
        source_used[example["source"]] += 1
        total_chars += sum(len(m["content"]) for m in messages)
        if len(current_ids) == seq_len:
            finish_block()
    finish_block()

    block_tensor = torch.tensor(blocks_ids, dtype=torch.int32)
    label_tensor = torch.tensor(blocks_labels, dtype=torch.int32)
    payload = {
        "input_ids": block_tensor,
        "labels": label_tensor,
        "seq_len": seq_len,
    }
    stats = {
        "examples_available": len(examples),
        "examples_used": used,
        "examples_skipped_too_long": skipped_too_long,
        "blocks": len(blocks_ids),
        "tokens_total": len(blocks_ids) * seq_len,
        "supervised_target_tokens": label_tokens,
        "mean_chars_per_example": round(total_chars / max(used, 1), 1),
        "by_source_used": dict(source_used),
        "by_source_skipped": dict(source_skipped),
    }
    return payload, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _read_split(directory: Path, split: str, source: str) -> list[dict]:
    split_dir = directory / split
    if not split_dir.exists():
        return []
    return build_dailydialog_examples(split_dir, source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milltron-50m-v1-test.json")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--dailydialog-dir", default="data/raw/dailydialog")
    parser.add_argument("--synthetic-train", type=int, default=60000)
    parser.add_argument("--synthetic-valid", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-dailydialog", action="store_true")
    parser.add_argument(
        "--profile", choices=["full", "focus", "memory"], default="full",
        help="'focus': more facts/math/memory; 'memory': context-copying drill with diverse names",
    )
    parser.add_argument(
        "--tokenizer-from", default=None,
        help="reuse a tokenizer JSON instead of training a new BPE (needed for fine-tuning)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seq_len = args.seq_len or int(cfg.get("training", {}).get("seq_len", 128))
    vocab_size = args.vocab_size or int(cfg["model"]["vocab_size"])

    start = time.time()
    if args.profile == "focus":
        bucket_weights, name_pool, preference_categories = FOCUS_BUCKET_WEIGHTS, None, None
    elif args.profile == "memory":
        bucket_weights = MEMORY_BUCKET_WEIGHTS
        name_pool = DIVERSE_NAMES
        preference_categories = DIVERSE_PREFERENCE_CATEGORIES
    else:
        bucket_weights, name_pool, preference_categories = None, None, None
    print(f"[data] generating {args.synthetic_train:,} synthetic training dialogues ...", flush=True)
    synthetic_train = generate_examples(
        args.synthetic_train,
        seed=args.seed,
        bucket_weights=bucket_weights,
        names=name_pool,
        categories=preference_categories,
        profile_name=args.profile,
    )
    print(f"[data] generating {args.synthetic_valid:,} synthetic validation dialogues ...", flush=True)
    synthetic_valid = generate_examples(
        args.synthetic_valid,
        seed=args.seed + 1,
        bucket_weights=bucket_weights,
        names=name_pool,
        categories=preference_categories,
        profile_name=args.profile,
    )

    daily_train: list[dict] = []
    daily_valid: list[dict] = []
    if not args.no_dailydialog:
        dd_dir = Path(args.dailydialog_dir)
        print("[data] reading DailyDialog ...", flush=True)
        daily_train = _read_split(dd_dir, "train", "dailydialog-train")
        daily_valid = _read_split(dd_dir, "validation", "dailydialog-valid")
        daily_test = _read_split(dd_dir, "test", "dailydialog-test")
        print(
            f"[data] DailyDialog windows: train={len(daily_train):,}, "
            f"valid={len(daily_valid):,}, test={len(daily_test):,}",
            flush=True,
        )
        if daily_test:
            with open(out / "dailydialog_test.jsonl", "w", encoding="utf-8") as f:
                for ex in daily_test:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    else:
        daily_test = []

    train_examples = synthetic_train + daily_train
    valid_examples = synthetic_valid + daily_valid
    valid_shuffled = list(valid_examples)
    random.Random(args.seed + 11).shuffle(valid_shuffled)
    with open(out / "valid_examples.jsonl", "w", encoding="utf-8") as f:
        for ex in valid_shuffled:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(out / "train_examples_preview.jsonl", "w", encoding="utf-8") as f:
        preview = list(train_examples)
        random.Random(args.seed + 12).shuffle(preview)
        for ex in preview[:200]:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    if args.tokenizer_from:
        tokenizer = MilltronTokenizer.load(args.tokenizer_from)
        if tokenizer.vocab_size != vocab_size:
            raise ValueError(
                f"tokenizer from {args.tokenizer_from} has vocab {tokenizer.vocab_size}, "
                f"but config requests {vocab_size}"
            )
        tokenizer.save(out / "tokenizer.json")
        print(f"[data] reused tokenizer from {args.tokenizer_from}", flush=True)
    elif (out / "tokenizer.json").exists():
        print("[data] reusing existing tokenizer.json", flush=True)
        tokenizer = MilltronTokenizer.load(out / "tokenizer.json")
        if tokenizer.vocab_size != vocab_size:
            raise ValueError(
                f"existing tokenizer has vocab {tokenizer.vocab_size}, "
                f"but config requests {vocab_size}; remove {out / 'tokenizer.json'} to rebuild"
            )
    else:
        print(f"[data] training {vocab_size:,}-token byte-level BPE ...", flush=True)
        texts = [
            message["content"]
            for ex in train_examples
            for message in ex["messages"]
        ]
        tokenizer = MilltronTokenizer.train(
            texts, vocab_size=vocab_size, min_frequency=2, show_progress=True
        )
        tokenizer.save(out / "tokenizer.json")

    print("[data] packing training blocks ...", flush=True)
    train_payload, train_stats = pack_blocks(
        train_examples, tokenizer, seq_len, tokenizer.pad_id,
        seed=args.seed + 21, shuffle=True,
    )
    torch.save(train_payload, out / "train.pt")

    print("[data] packing validation blocks ...", flush=True)
    valid_payload, valid_stats = pack_blocks(
        valid_examples, tokenizer, seq_len, tokenizer.pad_id,
        seed=args.seed + 22, shuffle=True,
    )
    torch.save(valid_payload, out / "valid.pt")

    stats = {
        "seq_len": seq_len,
        "vocab_size": tokenizer.vocab_size,
        "profile": args.profile,
        "synthetic_train_examples_generated": len(synthetic_train),
        "synthetic_valid_examples_generated": len(synthetic_valid),
        "dailydialog_train_examples_windows": len(daily_train),
        "dailydialog_valid_examples_windows": len(daily_valid),
        "dailydialog_test_examples_windows": len(daily_test),
        "train": train_stats,
        "valid": valid_stats,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    save_json(stats, out / "stats.json")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[data] done in {time.time() - start:.1f}s -> {out}")


if __name__ == "__main__":
    main()
