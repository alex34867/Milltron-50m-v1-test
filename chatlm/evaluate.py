"""Evaluate a Milltron 50m-v1-test checkpoint: validation loss + scripted held-out dialogues."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .checkpoint import load_checkpoint
from .generation import generate_reply
from .train import evaluate, pick_device


def _load_cases(path: str | Path) -> list[dict[str, Any]]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def _check(reply: str, spec: dict[str, Any]) -> tuple[bool, str]:
    text = reply.lower().strip()
    reasons = []
    if "any" in spec and not any(str(x).lower() in text for x in spec["any"]):
        reasons.append(f"missing any of {spec['any']}")
    if "all" in spec and not all(str(x).lower() in text for x in spec["all"]):
        reasons.append(f"missing all of {spec['all']}")
    if "min_chars" in spec and len(text) < int(spec["min_chars"]):
        reasons.append(f"shorter than {spec['min_chars']} chars")
    return (not reasons), "; ".join(reasons)


def run_case(
    model,
    tokenizer,
    case: dict[str, Any],
    *,
    max_new_tokens: int,
    repetition_penalty: float,
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    replies: list[str] = []
    checks_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for spec in case.get("checks", []):
        checks_by_turn[int(spec.get("turn", 0))].append(spec)
    turn_results: list[dict[str, Any]] = []
    for turn, user_text in enumerate(case["turns"]):
        history.append({"role": "user", "content": user_text})
        reply = generate_reply(
            model,
            tokenizer,
            history,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=repetition_penalty,
            seed=None,
        ).strip()
        # Keep a placeholder in the history if the model stopped immediately,
        # so the next user turn still has a valid alternating conversation.
        history.append({"role": "assistant", "content": reply or "(no reply)"})
        replies.append(reply)
        for spec in checks_by_turn.get(turn, []):
            passed, reason = _check(reply, spec)
            turn_results.append(
                {"turn": turn, "passed": passed, "reason": reason, "reply": reply, "spec": spec}
            )
    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "passed": all(x["passed"] for x in turn_results) if turn_results else None,
        "replies": replies,
        "checks": turn_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/milltron-50m-v1-test.best.pt")
    parser.add_argument("--cases", default="data/eval_cases.jsonl")
    parser.add_argument("--valid-data", default="data/processed/valid.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--skip-cases", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--validation-batches", type=int, default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    device = pick_device(args.device)
    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device=device)
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "metadata": metadata,
        "device": str(device),
        "cases": [],
    }
    started = time.time()

    if not args.skip_validation:
        valid_path = Path(args.valid_data)
        if valid_path.exists():
            valid = torch.load(valid_path, map_location="cpu", weights_only=True)
            print(f"[validation] {valid['input_ids'].size(0):,} blocks ...", flush=True)
            t0 = time.time()
            val = evaluate(
                model,
                valid,
                batch_size=8,
                device=device,
                max_batches=args.validation_batches,
                seed=2027,
                amp=device.type != "cpu",
            )
            report["validation"] = val
            print(
                f"[validation] loss {val['loss']:.4f} | ppl {val['perplexity']:.2f} | "
                f"token accuracy {val['token_accuracy']:.3%} | {val['tokens']:,} tokens "
                f"| {time.time() - t0:.1f}s",
                flush=True,
            )
        else:
            print(f"[validation] not found: {valid_path}; skipping", flush=True)
    if not args.skip_cases:
        cases = _load_cases(args.cases)
        print(f"[cases] {len(cases)} held-out conversations", flush=True)
        for i, case in enumerate(cases, 1):
            result = run_case(
                model,
                tokenizer,
                case,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
            )
            report["cases"].append(result)
            verdict = "PASS" if result["passed"] else ("----" if result["passed"] is None else "FAIL")
            print(f"\n[{i:02d}] {verdict} {case['id']} ({result['category']})", flush=True)
            for turn, reply in enumerate(result["replies"]):
                print(f"  You ({turn}): {case['turns'][turn]}", flush=True)
                print(f"  Milltron({turn}): {reply}", flush=True)
            for check in result["checks"]:
                if not check["passed"]:
                    print(f"  ! turn {check['turn']}: {check['reason']}", flush=True)
        graded = [c for c in report["cases"] if c["passed"] is not None]
        if graded:
            passed = sum(1 for c in graded if c["passed"])
            print(f"\n[cases] {passed}/{len(graded)} passed", flush=True)
            by_cat: dict[str, Counter] = defaultdict(Counter)
            for c in graded:
                by_cat[c["category"]]["passed" if c["passed"] else "failed"] += 1
            for cat in sorted(by_cat):
                c = by_cat[cat]
                print(f"  {cat:10s} {c['passed']}/{c['passed'] + c['failed']}", flush=True)
            report["case_summary"] = {
                "passed": passed,
                "total": len(graded),
                "by_category": {
                    cat: {"passed": counts["passed"], "total": counts["passed"] + counts["failed"]}
                    for cat, counts in sorted(by_cat.items())
                },
            }
    report["elapsed_seconds"] = round(time.time() - started, 1)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[report] {path}", flush=True)


if __name__ == "__main__":
    main()
