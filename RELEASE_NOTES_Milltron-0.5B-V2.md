# Milltron-0.5B-V2

这是独立发布的新模型 **Milltron-0.5B-V2**。它不替换、也不修改原来的
`Milltron-50M-1.1-test` Release。

## 这个版本是什么

- 模型名：**Milltron-0.5B-V2**
- 参数量：494,032,768（约 0.5B）
- 底座：Qwen2.5-0.5B-Instruct（Apache-2.0），在冻结底座上做 LoRA 微调后合并
- 目的：修复 50M v1 在开放问题上答非所问、前言不搭后语的问题
- 不是 50M 架构的放大版，也不是从零训练

## 效果

| 检查 | 50M v1 | Milltron-0.5B-V2 |
|---|---:|---:|
| 截图里的 `What can you do` / `Write a story` 等 6 项连贯性检查 | 2/6 | **6/6** |
| 47 项上下文记忆压力测试 | 34/47 | **47/47** |
| 旧 39 项常设检查 | 36/39 | **38/39** |
| 将参数规模断言更新为 0.5B 后的 39 项 | — | **39/39** |

旧 39 项中唯一失败的是 `identity-size`：旧检查要求回答 50M 参数。V2 已正确回答
约 500M 参数；`data/eval_cases_v2.jsonl` 只把这一项更新为 0.5B 预期，其余
检查完全不变。模型仍可能犯事实错误，不能替代医生、心理治疗师或紧急服务。

## 附件

- `Milltron-0.5B-V2-deploy.zip`：完整部署包，包含合并模型、推理/评测代码、
  README、依赖清单和评测数据。
- `Milltron-0.5B-V2.safetensors`：合并后的权重文件（约 942 MB）。
- `Milltron-0.5B-V2-LoRA.zip`：LoRA 适配器（约 34 MB），需要搭配
  Qwen2.5-0.5B-Instruct 底座。
- `SHA256SUMS.txt`：以上附件的 SHA-256。

## 快速开始

解压 `Milltron-0.5B-V2-deploy.zip` 后，在 `Milltron-0.5B-V2` 目录运行：

```bash
python -m pip install -r finetune/requirements.txt
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2 \
  --prompt "Write a story"
```

交互聊天去掉 `--prompt` 即可。需要 Python 3.10+，支持 CPU、Apple Silicon
MPS 或 CUDA。详情见包内 README 和 `finetune/README.md`。

本 Release 目前提供源码部署包；Windows 一体便携包（内嵌 Python）尚未为
0.5B V2 制作，Windows 用户需要先安装 Python 3.10+ 和 requirements。

## 数据与许可

底座 Qwen2.5-0.5B-Instruct 为 Apache-2.0；通用指令数据 Stanford Alpaca 为
CC BY-NC 4.0；还使用了本仓库的合成对话、记忆任务和人工说明。由于
DailyDialog/Alpaca 的非商业条款，此模型仅供个人学习、研究和非商业用途。
