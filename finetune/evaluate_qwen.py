"""Evaluate a Qwen2.5-0.5B + LoRA Milltron candidate on scripted cases."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from chatlm.evaluate import _check, _load_cases
from finetune.qwen_data import INFERENCE_SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model", default=None, help="merged standalone model directory")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.model:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, low_cpu_mem_usage=True
        )
    else:
        if not args.adapter:
            raise SystemExit("pass --model or --adapter")
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        model = AutoModelForCausalLM.from_pretrained(
            args.base, dtype=torch.float16, low_cpu_mem_usage=True
        )
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.to(args.device).eval()
    device = torch.device(args.device)
    started = time.time()
    results = []
    for i, case in enumerate(_load_cases(args.cases), 1):
        history: list[dict[str, str]] = []
        replies: list[str] = []
        checks: list[dict] = []
        checks_by_turn: dict[int, list[dict]] = defaultdict(list)
        for spec in case.get("checks", []):
            checks_by_turn[int(spec.get("turn", 0))].append(spec)
        for turn, user_text in enumerate(case["turns"]):
            history.append({"role": "user", "content": user_text})
            messages = [{"role": "system", "content": INFERENCE_SYSTEM_PROMPT}] + history
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            reply = tokenizer.decode(
                output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            replies.append(reply)
            history.append({"role": "assistant", "content": reply or "(no reply)"})
            for spec in checks_by_turn.get(turn, []):
                ok, reason = _check(reply, spec)
                checks.append(
                    {
                        "turn": turn,
                        "passed": ok,
                        "reason": reason,
                        "reply": reply,
                        "spec": spec,
                    }
                )
        passed = all(x["passed"] for x in checks) if checks else None
        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "passed": passed,
                "replies": replies,
                "checks": checks,
            }
        )
        verdict = "PASS" if passed else ("----" if passed is None else "FAIL")
        print(
            f"[{i:02d}] {verdict} {case['id']} | {replies[-1][:140]!r}",
            flush=True,
        )
        for check in checks:
            if not check["passed"]:
                print(
                    f"  ! {case['id']} turn {check['turn']}: {check['reason']}",
                    flush=True,
                )

    graded = [r for r in results if r["passed"] is not None]
    summary = {
        "passed": sum(1 for r in graded if r["passed"]),
        "total": len(graded),
        "by_category": {},
    }
    by_cat: dict[str, Counter] = defaultdict(Counter)
    for result in graded:
        by_cat[result["category"]]["passed" if result["passed"] else "failed"] += 1
    for category in sorted(by_cat):
        counts = by_cat[category]
        summary["by_category"][category] = {
            "passed": counts["passed"],
            "total": counts["passed"] + counts["failed"],
        }
    report = {
        "base": args.base,
        "model": args.model,
        "adapter": args.adapter,
        "system_prompt": INFERENCE_SYSTEM_PROMPT,
        "device": args.device,
        "cases": results,
        "case_summary": summary,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    Path(args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
