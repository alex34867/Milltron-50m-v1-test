"""Talk to a trained Milltron 50m-v1-test checkpoint in the terminal.

    python -m chatlm.chat --checkpoint checkpoints/milltron-50m-v1-test.best.pt

Commands inside the chat: /help, /reset, /temp <value>, /exit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .checkpoint import load_checkpoint
from .chat_format import Message
from .generation import generate_reply
from .model import MilltronForCausalLM
from .tokenizer import MilltronTokenizer
from .train import pick_device


def _format_meta(metadata: dict) -> str:
    pieces = []
    if "parameter_count" in metadata:
        pieces.append(f"{metadata['parameter_count']:,} parameters")
    if "step" in metadata and metadata["step"] is not None:
        pieces.append(f"step {metadata['step']}")
    if metadata.get("val_loss") is not None:
        pieces.append(f"val loss {metadata['val_loss']:.3f}")
    return " | ".join(pieces)


def _sample(
    model: MilltronForCausalLM,
    tokenizer: MilltronTokenizer,
    history: list[Message],
    args: argparse.Namespace,
) -> str:
    reply = generate_reply(
        model,
        tokenizer,
        history,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    return reply.strip() or "(I'm not sure what to say yet.)"


def run_interactive(
    model: MilltronForCausalLM,
    tokenizer: MilltronTokenizer,
    args: argparse.Namespace,
) -> None:
    history: list[Message] = []
    print("Milltron chat is ready. Type /help for commands, /exit to quit.")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nMilltron: Bye! Take care.")
            break
        if not user_text:
            continue
        if user_text.startswith("/"):
            command, _, argument = user_text[1:].partition(" ")
            command = command.lower()
            if command in {"exit", "quit", "q"}:
                print("Milltron: Bye! Take care.")
                break
            if command in {"reset", "clear"}:
                history.clear()
                print("[conversation reset]")
                continue
            if command == "help":
                print(
                    "Commands: /reset clear the conversation, /temp <value> set "
                    "sampling temperature (0 = greedy), /exit quit."
                )
                continue
            if command == "temp":
                try:
                    value = float(argument)
                    if value < 0:
                        raise ValueError
                    args.temperature = value
                    print(f"[temperature = {value}]")
                except ValueError:
                    print("Usage: /temp 0.7 (a non-negative number)")
                continue
            print("Unknown command. Type /help for help.")
            continue

        history.append({"role": "user", "content": user_text})
        started = time.time()
        try:
            reply = _sample(model, tokenizer, history, args)
        except Exception as exc:  # keep an interactive session alive after an error
            print(f"[generation error: {exc}]")
            history.pop()
            continue
        print(f"Milltron: {reply}")
        print(f"      [{time.time() - started:.2f}s]")
        history.append({"role": "assistant", "content": reply})
        # fit_history_to_budget() also trims if needed; keep stored history bounded.
        if len(history) > 24:
            history = history[-24:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/milltron-50m-v1-test.best.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prompt", help="ask one question, print the reply, and exit")
    args = parser.parse_args()

    device = pick_device(args.device)
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(
            f"checkpoint not found: {ckpt}\nTrain first or pass --checkpoint <path>."
        )
    model, tokenizer, metadata = load_checkpoint(ckpt, device=device)
    info = _format_meta(metadata)
    print(f"Milltron 50m-v1-test | {info} | device {device.type} | checkpoint {ckpt.name}")
    if args.prompt:
        history = [{"role": "user", "content": args.prompt}]
        reply = _sample(model, tokenizer, history, args)
        print(f"You: {args.prompt}")
        print(f"Milltron: {reply}")
        return
    run_interactive(model, tokenizer, args)


if __name__ == "__main__":
    main()
