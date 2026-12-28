# Milltron-0.5B-V2

2026-12-28：50M v1 在用户反馈“前言不搭后语”后，增加了这个 **0.5B** 候选。
它基于 `Qwen2.5-0.5B-Instruct`（Apache-2.0）做 LoRA 微调，**不是从零训练**；
50M v1 和 `Milltron-50M-1.1-test` Release 都保持不变。

已作为独立 GitHub Release
[Milltron-0.5B-V2](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-0.5B-V2)
发布，包含 deploy zip、合并权重、LoRA 适配器和 SHA256 校验和。

## 结果

- 6 项连贯性检查（包含反馈里的 `What can you do`、`Write a story`）：**6/6**
  （50M v1 为 2/6）。
- 47 项记忆压测：**47/47**（50M v1 为 34/47）。
- 原 39 项常设检查：**38/39**；唯一失败是旧 `identity-size` 仍断言 50M 参数。
  Milltron-0.5B-V2 正确回答约 5 亿参数，所以 `data/eval_cases_v2.jsonl` 仅把这一项改成
  500M 预期，其余检查完全不变，得 **39/39**。
- 合并后模型参数量：494,032,768；LoRA 可训练参数 8,798,208。

报告在：

- `reports/evaluation-qwen-v2.json`：新版 39 项，39/39。
- `reports/evaluation-qwen-v2-old-cases.json`：旧 39 项，38/39。
- `reports/evaluation-qwen-v2-memory.json`：47 项记忆，47/47。
- `reports/evaluation-qwen-v2-coherence.json`：6 项连贯性，6/6。
- `reports/evaluation-coherence-50m-baseline.json`：旧 50M 在相同 6 项上的
  基线，2/6。

## 训练概要

1. 从 Qwen2.5-0.5B-Instruct 的本地快照加载底座，冻结底座，添加 LoRA
   （r=16、alpha=32、dropout=0.05，目标为 attention 和 MLP 的七个投影层）。
2. 用 `finetune/qwen_data.py` 生成混合指令数据：Alpaca 通用指令、故事、合成对话、
   自动记忆任务，以及人工能力/身份/安全/限制说明。
3. 第一轮 300 步（`checkpoints/qwen_lora_v2/checkpoint-0300`），随后用记忆和
   人工说明权重更高的 balanced 集训练 300 步（`qwen_lora_v3`），最后用更多
   自伤求助、无聊、时间、能力说明的 correction 集训练 300 步（`qwen_lora_v4`）。
   0.5B 在 8 GB M1 上训练时用 `batch=4`、长度上限 256、梯度检查点，需分阶段
   保存，避免 MPS 连续训练后的内存压力。
4. 取 `checkpoints/qwen_lora_v4/checkpoint-0300`（对外提供的持久副本在
   `finetune/adapters/Milltron-0.5B-V2/`），合并 LoRA 保存成
   `checkpoints/Milltron-0.5B-V2/`（约 953 MB，未提交 Git）；2026-12-28 的
   独立 Release 也发布了合并权重和 deploy zip。

## 运行

安装依赖：

```bash
python -m pip install -r finetune/requirements.txt
```

加载合并后的模型并启动：

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2
```

单轮：

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2 \
  --prompt "Write a story" --max-new-tokens 256
```

也可以用原始底座 + LoRA 适配器，不必合并：

```bash
python -m finetune.qwen_chat \
  --base <Qwen2.5-0.5B-Instruct 快照目录> \
  --adapter finetune/adapters/Milltron-0.5B-V2
```

复测：

```bash
python -m finetune.evaluate_qwen \
  --model checkpoints/Milltron-0.5B-V2 \
  --cases data/eval_cases_v2.jsonl \
  --report reports/evaluation-qwen-v2.json
```

推理时使用 `finetune/qwen_data.py` 的 `INFERENCE_SYSTEM_PROMPT`（比训练时提示词
多了更具体的安全、能力和限制说明）。训练数据仍留在 `data/qwen_sft/`（未提交）。

## 数据与许可

- 底座：**Qwen2.5-0.5B-Instruct**，Apache-2.0，<https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>。
- 通用指令数据：**Stanford Alpaca**，CC BY-NC 4.0，<https://github.com/tatsu-lab/stanford_alpaca>。
- 另用本仓库的合成对话、自动记忆任务和人工编写的安全/身份/能力/限制说明。

因此这个候选和 50M 版一样只能用于个人学习、研究和非商业用途。它仍是约 0.5B
的小模型，会犯事实错误，不能替代医生、心理治疗师或紧急服务。
