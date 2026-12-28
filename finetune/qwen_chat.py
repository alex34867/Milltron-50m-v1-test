"""Chat with the Qwen2.5-0.5B-based Milltron v2 candidate."""

from __future__ import annotations

import argparse

import torch

from finetune.qwen_data import INFERENCE_SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="checkpoints/milltron-500m-v2-test",
        help="standalone merged model directory",
    )
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--prompt", default=None, help="ask one question and exit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.adapter:
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        base = AutoModelForCausalLM.from_pretrained(
            args.base, dtype=torch.float16, low_cpu_mem_usage=True
        )
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, low_cpu_mem_usage=True
        )
    model.to(args.device).eval()
    device = torch.device(args.device)
    history: list[dict[str, str]] = []

    def reply(user_text: str) -> str:
        history.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": INFERENCE_SYSTEM_PROMPT}] + history
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)
        generate_kwargs = {"max_new_tokens": args.max_new_tokens, "use_cache": True}
        if args.temperature > 0:
            generate_kwargs.update(
                do_sample=True, temperature=args.temperature, top_p=0.9
            )
        else:
            generate_kwargs["do_sample"] = False
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                **generate_kwargs,
            )
        answer = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        history.append({"role": "assistant", "content": answer or "(no reply)"})
        return answer

    if args.prompt is not None:
        print(reply(args.prompt))
        return
    print("Milltron 0.5B v2 (Qwen2.5-0.5B + LoRA). Type /help, /reset or /exit.")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            break
        if user_text == "/reset":
            history.clear()
            print("Conversation reset.")
            continue
        if user_text == "/help":
            print("/reset clears the conversation; /exit quits.")
            continue
        print(f"Milltron: {reply(user_text)}")


if __name__ == "__main__":
    main()
