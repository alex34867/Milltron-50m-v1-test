# Milltron-0.5B-V2

2026-12-28: After user feedback that the 50M v1 was "incoherent", we added this **0.5B** candidate.
It is LoRA fine-tuned from `Qwen2.5-0.5B-Instruct` (Apache-2.0), and **was not trained from scratch**;
the 50M v1 and the `Milltron-50M-1.1-test` Release remain unchanged.

It has been published as a standalone GitHub Release
[Milltron-0.5B-V2](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-0.5B-V2),
which includes the deploy zip, merged weights, LoRA adapter, and SHA256 checksums.

## Results

- 6 coherence checks (including `What can you do` and `Write a story` from the feedback): **6/6**
  (2/6 for 50M v1).
- 47 memory stress tests: **47/47** (34/47 for 50M v1).
- The original 39 standard checks: **38/39**; the only failure is that the old `identity-size` check still asserts 50M parameters.
  Milltron-0.5B-V2 correctly answers about 500 million parameters, so `data/eval_cases_v2.jsonl` changes only this one item to the
  500M expectation, leaving all other checks completely unchanged and giving **39/39**.
- Merged model parameter count: 494,032,768; LoRA trainable parameters: 8,798,208.

Reports:

- `reports/evaluation-qwen-v2.json`: new 39 checks, 39/39.
- `reports/evaluation-qwen-v2-old-cases.json`: old 39 checks, 38/39.
- `reports/evaluation-qwen-v2-memory.json`: 47 memory checks, 47/47.
- `reports/evaluation-qwen-v2-coherence.json`: 6 coherence checks, 6/6.
- `reports/evaluation-coherence-50m-baseline.json`: the old 50M baseline on the same 6 checks,
  2/6.

## Training summary

1. Load the base model from a local snapshot of Qwen2.5-0.5B-Instruct, freeze the base, and add LoRA
   (r=16, alpha=32, dropout=0.05; targets are the seven attention and MLP projection layers).
2. Use `finetune/qwen_data.py` to generate mixed instruction data: general Alpaca instructions, stories,
   synthetic dialogue, automatic memory tasks, and handwritten capability/identity/safety/limitation
   descriptions.
3. A first 300-step round (`checkpoints/qwen_lora_v2/checkpoint-0300`), then 300 steps on a balanced set
   with higher weight for memory and handwritten examples (`qwen_lora_v3`), and finally 300 steps on a
   correction set with more examples for self-harm requests, boredom, time, and code-capability
   descriptions (`qwen_lora_v4`). On an 8 GB M1, the 0.5B model was trained with `batch=4`, a 256-token
   length cap, and gradient checkpointing; checkpoints were saved in stages to avoid memory pressure
   after continuous MPS training.
4. Take `checkpoints/qwen_lora_v4/checkpoint-0300` (the persistent copy provided externally is in
   `finetune/adapters/Milltron-0.5B-V2/`), merge the LoRA, and save as
   `checkpoints/Milltron-0.5B-V2/` (about 953 MB, not committed to Git); the 2026-12-28
   standalone Release also publishes the merged weights and deploy zip.

## Running

Install dependencies:

```bash
python -m pip install -r finetune/requirements.txt
```

Load the merged model and start:

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2
```

One-shot:

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2 \
  --prompt "Write a story" --max-new-tokens 256
```

You can also use the original base model + LoRA adapter without merging:

```bash
python -m finetune.qwen_chat \
  --base <Qwen2.5-0.5B-Instruct snapshot directory> \
  --adapter finetune/adapters/Milltron-0.5B-V2
```

Re-evaluate:

```bash
python -m finetune.evaluate_qwen \
  --model checkpoints/Milltron-0.5B-V2 \
  --cases data/eval_cases_v2.jsonl \
  --report reports/evaluation-qwen-v2.json
```

Inference uses `INFERENCE_SYSTEM_PROMPT` from `finetune/qwen_data.py` (it has more specific safety,
capability, and limitation instructions than the training prompt). The training data remains in
`data/qwen_sft/` (not committed).

## Data and licenses

- Base model: **Qwen2.5-0.5B-Instruct**, Apache-2.0, <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>.
- General instruction data: **Stanford Alpaca**, CC BY-NC 4.0, <https://github.com/tatsu-lab/stanford_alpaca>.
- Also used: synthetic dialogue from this repository, automatic memory tasks, and handwritten safety/identity/capability/limitation descriptions.

Therefore this candidate, like the 50M version, is for personal study, research, and non-commercial
use only. It is still a small model of about 0.5B; it can make factual mistakes and cannot replace a
doctor, psychotherapist, or emergency service.
