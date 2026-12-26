# Milltron 50m-v1-test

一个用 Python + PyTorch 从零训练的英文对话小模型。它在对话中自称
**Milltron**，`Milltron 50m-v1-test` 是完整的项目/版本名。

- **参数：** 49,994,240（约 50M；词嵌入与输出层共享权重）
- **架构：** 14 层 × 512 维 decoder-only Transformer，8 个注意力头，SwiGLU，RoPE，RMSNorm
- **词表：** 4,096-token byte-level BPE（含 6 个特殊 token）
- **上下文：** 训练 128 tokens；推理上限 512 tokens
- **权重：** `checkpoints/milltron-50m-v1-test.best.pt`（约 100 MB）
- **能力范围：** 简单英文闲聊、自我介绍、常见小知识、少量算术、情绪回应、简单笑话和限制说明

> 这是一个教学/实验性质的 50M 小模型，不是通用聊天助手。请先读
> [已知限制](#已知限制)。

## 快速开始

要求：Python 3.10+、能安装 PyTorch。没有 GPU 也能用 CPU 运行；有 Apple
Silicon MPS 或 NVIDIA CUDA 时会自动使用。

```bash
git clone git@github.com:alex34867/Milltron-50m-v1-test.git
cd Milltron-50m-v1-test

python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python -m chatlm.chat --checkpoint checkpoints/milltron-50m-v1-test.best.pt
```

Windows PowerShell 的激活命令是 `.venv\Scripts\Activate.ps1`。如果仓库已设为
公开，也可以使用 HTTPS 地址
`https://github.com/alex34867/Milltron-50m-v1-test.git` 克隆。

也可以用可编辑安装：

```bash
python -m pip install -e .
milltron-chat
```

单轮提问并退出：

```bash
python -m chatlm.chat \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --prompt "What's your name?" --temperature 0
```

交互命令：`/help`、`/reset`、`/temp <value>`（0 为贪心解码）、`/exit`。
在 macOS/Linux 下也可以运行仓库里的 `./start_chat.command`；它会使用同目录的
`.venv`。

## 示例对话

下面是对仓库内最终 checkpoint 的实际贪心解码结果（`temperature=0`）：

```text
You: Hi! My name is Alex.
Milltron: Hi Alex! It's nice to meet you.
You: What's my name?
Milltron: You're Alex, of course!
You: Tell me a joke.
Milltron: Sure! What do you call a bear with no teeth? A gummy bear!
You: Thanks!
Milltron: You're welcome! I'm here whenever you want to talk.
```

一些单轮实际输出：

| 输入 | Milltron 的回复 |
|---|---|
| What's your name? | My name is Milltron. And you? |
| What's the capital of France? | Paris. |
| What is 13 + 6? | The answer is 19. |
| I feel sad today. | I'm sorry you're feeling sad. I'm here to listen. Would you like to tell me what happened? |
| What's the weather like? | I can't check the weather because I don't have internet access. You could look at a weather app or website. |

## 模型结构

`chatlm/model.py` 实现了一个 LLaMA 风格的 decoder-only Transformer：

| 部分 | 配置 |
|---|---|
| Token embedding | 4,096 × 512，和 `lm_head` 共享权重 |
| Transformer blocks | 14 层 |
| Attention | 8 个查询头，`q/k/v/o` 四个无偏置线性层，头维度 64 |
| 位置编码 | RoPE，`theta = 10000` |
| MLP | SwiGLU：`down(silu(gate(x)) * up(x))`，隐藏宽度 1,544 |
| 归一化 | 前置 RMSNorm（每个 block 两个，最后再一个） |
| 正则化 | dropout 0 |
| 上下文窗口 | `max_seq_len = 512`，训练时用前 128 个 token |

参数量：

```text
embedding: 4096 × 512 = 2,097,152
每层: 4 × 512² + 3 × 512 × 1544 + 2 × 512 = 3,421,184
14 层: 47,896,576
最后 RMSNorm: 512
总计: 49,994,240
```

与 50,000,000 只差 5,760 个参数（少 0.0115%）。

对话格式：

```text
<|bos|><|user|>...<|eos|><|assistant|>...<|eos|><|user|>...<|eos|><|assistant|>
```

训练时只对 assistant 回复（以及结束回复的 `<|eos|>`）计算交叉熵；user 内容、
角色标记和 padding 的标签是 `-100`。生成是普通的自回归 next-token 预测，
使用 KV cache；遇到 `<|eos|>` 或结构 token 时停止。上下文超预算时优先丢弃
最早的一轮对话。

checkpoint 是单个文件，包含 fp16 权重、模型配置、BPE 分词器和训练元数据。
加载后会创建 fp32 模型，默认在 CUDA → MPS → CPU 中选择设备。

## 数据与训练

训练语料是英文，混合了以下来源：

- **合成对话**（`chatlm/synthetic.py`）：问候、身份/能力说明、常识问答、简单
  算术、情绪回应、笑话、安全和多轮短对话，也包含“记住名字/偏好”的小任务。
- **DailyDialog**（英文日常对话，官方 train/validation）：清洗、去空格分词、
  过滤少量不适当内容后切成短窗口；验证集不参与训练。
- 训练包括基础对话训练、聚焦 SFT 和两轮名称身份适配。最终采用的权重路径共
  四个阶段、2,150 个优化步、4,403,200 个训练 token；每步 8 条序列 × 2 次梯度
  累积（2,048 tokens）。最后一个阶段采用 step 50 的早停 checkpoint。

训练数据缓存（`data/` 下除评测用例外）、中间 checkpoint 和 `.venv` 没有提交
到 Git，以免仓库过大；只提交最终 checkpoint。训练相关源码、配置和测试都在
仓库里，可以按需重新生成数据并从零训练：

```bash
# 没有 DailyDialog 时可以加 --no-dailydialog，仅用合成对话
python -m chatlm.build_data \
  --config configs/milltron-50m-v1-test.json --out data/processed \
  --synthetic-train 45000 --synthetic-valid 2500

python -m chatlm.train \
  --config configs/milltron-50m-v1-test.json --data data/processed \
  --out checkpoints/milltron-base.pt

python -m chatlm.build_data \
  --config configs/milltron-50m-v1-test.json --out data/focus \
  --synthetic-train 18000 --synthetic-valid 1500 --no-dailydialog \
  --profile focus --tokenizer-from data/processed/tokenizer.json --seed 777

python -m chatlm.train \
  --config configs/milltron-50m-v1-test-sft.json --data data/focus \
  --out checkpoints/milltron-sft.pt \
  --init-from checkpoints/milltron-base.best.pt
```

当前生成器已经直接使用自称 Milltron 的数据。更多训练配置（`*-identity.json`、
`*-selfname.json` 等）保留在 `configs/` 中供参考；从头训练通常不需要改名
阶段。重新训练得到的是新模型权重，数值不会与交付 checkpoint 逐位相同。

## 评测结果

最终 checkpoint 的完整记录：

- `reports/evaluation.json`：混合验证 loss 4.0061，困惑度 54.93，token 准确率
  46.61%（149,662 个目标 token）；39 项手写留出检查通过 **31/39**。
- `reports/evaluation-selfname-focus.json`：在自称适配数据的验证集上 loss
  0.0912，困惑度 1.10，token 准确率 95.65%（26,812 个目标 token）。这是
  模板化聚焦对话的分布内指标，不代表通用语言能力。

分类通过数（39 项人工检查，也用于选择最终 checkpoint）：

| 类别 | 通过 | 类别 | 通过 |
|---|---:|---|---:|
| 闲聊/笑话 | 3/3 | 身份 | 6/6 |
| 情绪回应 | 3/3 | 限制/不知道 | 5/5 |
| 简单事实 | 6/6 | 算术 | 3/4 |
| 建议/帮助 | 2/2 | 记忆（留出名字/偏好） | 1/8 |
| 安全回复 | 2/2 | **合计** | **31/39** |

评测文件在 `reports/`。检查采用关键词/长度规则并人工看过输出，只衡量有限
场景。也可以用仓库里的评测用例重新跑：

```bash
python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_cases.jsonl --skip-validation
```

## 已知限制

- **能力有限：** 约 5000 万参数、训练约 4.40M 个 token；学到的是浅层对话
  模式，不是通用推理器。训练中未出现的问题很可能答不好。
- **会犯错：** 事实、算术和英文语法都可能出错；回答听起来自信不代表正确。
- **记忆很短且不稳定：** 只在 512-token 上下文内工作。它能复述训练分布内
  常见名字/喜好，但 8 个留出的新名字/新偏好只对了 1 个；不能把“记住”当作
  可靠功能。算术也只有 3/4 道留出题正确。
- **没有实时信息：** 不能联网、看图片、听声音或读取真实时钟；没有实时天气、
  时间、新闻和体育结果。
- **没有真正情感或意识：** 它只是 next-token 预测程序，不应被当作心理治疗师、
  医生或紧急求助渠道。安全回复只是训练示例，不构成保证；遇到危险请联系
  当地紧急服务或可信赖的成年人/专业人士。
- **数据和风格偏差：** DailyDialog 来自社交媒体风格的生活对话，语料存在时代、
  文化和人群偏差；虽然做过少量过滤，仍可能产生不合适的输出。
- **不是通用聊天机器人：** 没有大规模预训练或 RLHF，复杂任务、代码、长文写作
  和多语言能力不在目标范围内。

## 数据来源与许可

- **合成对话**：由 `chatlm/synthetic.py` 生成，没有调用外部模型 API。
- **DailyDialog**：Y. Li et al., *DailyDialog: A Manually Labelled Multi-turn
  Dialogue Dataset*, IJCNLP 2017. 论文：<https://arxiv.org/abs/1710.08979>；
  数据集卡：<https://huggingface.co/datasets/li2017dailydialog/daily_dialog>。
  DailyDialog 的许可是 **CC BY-NC-SA 4.0**（署名—非商业性使用—相同方式共享）。
- 源代码按 [LICENSE](LICENSE) 中的 MIT 许可提供。DailyDialog 数据以及使用它
  训练出的 checkpoint 应视为仅供个人学习、研究和非商业用途，并遵循
  CC BY-NC-SA 4.0 的署名与相同方式共享要求。如需商业使用，请换用没有该限制
  的数据重新训练。

## 目录结构

```text
chatlm/
  config.py           模型配置与参数量计算
  model.py            LLaMA 风格 Transformer + KV cache
  tokenizer.py        byte-level BPE 分词器封装
  chat_format.py      对话模板与 SFT 标签
  generation.py       top-k / top-p 采样、KV cache 生成
  synthetic.py        英文合成对话生成器
  build_data.py       DailyDialog 清洗、分词器训练、数据打包
  train.py            AdamW、cosine 学习率、验证与 checkpoint
  checkpoint.py       单文件 checkpoint（权重 + 配置 + 分词器）
  chat.py             交互式终端聊天
  evaluate.py         验证集 loss + 留出对话评测
configs/              模型与各训练阶段配置
data/eval_cases.jsonl 留出评测对话（关键词检查）
checkpoints/milltron-50m-v1-test.best.pt  最终权重
reports/              最终评测报告
tests/                单元测试
start_chat.command    macOS/Linux 启动脚本（需要先建好 .venv）
```

## 测试

```bash
python -m pytest -q
```

测试覆盖：50M 配置的精确参数量、输出形状、未来 token 不泄漏、KV cache 与
完整前向数值一致、对话标签对齐与截断、分词器往返、checkpoint 往返、生成
参数等，共 19 项。开发环境版本：Python 3.15.2、PyTorch 2.16.0、tokenizers
0.22.2；`requirements.txt` 把 tokenizers 固定在 `<1.0`（1.0 移除了这里用到的
trainer API）。
