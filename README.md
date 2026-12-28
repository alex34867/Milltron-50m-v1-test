# Milltron 50m-v1-test

一个用 Python + PyTorch 从零训练的英文对话小模型。它在对话中自称
**Milltron**，`Milltron 50m-v1-test` 是完整的项目/版本名。

- **参数：** 49,994,240（约 50M；词嵌入与输出层共享权重）
- **架构：** 14 层 × 512 维 decoder-only Transformer，8 个注意力头，SwiGLU，RoPE，RMSNorm
- **词表：** 4,096-token byte-level BPE（含 6 个特殊 token）
- **上下文：** 推理上限 512 tokens；记忆 SFT 训练长度 384 tokens（基础/聚焦阶段为 128）
- **权重：** `checkpoints/milltron-50m-v1-test.best.pt`（约 100 MB）
- **能力范围：** 简单英文闲聊、自我介绍、常见小知识、少量算术、情绪回应、简单笑话、限制说明，以及对话内的名字/偏好记忆

> 这是一个教学/实验性质的 50M 小模型，不是通用聊天助手。请先读
> [已知限制](#已知限制)。

> **2026-12-28 更新 — Milltron-0.5B-V2（新发布）**：针对 50M 版跑题、前言不搭后语
> 的问题，新增 0.5B 版（基于 Qwen2.5-0.5B-Instruct 的 LoRA 微调）。它会直接回答
> “What can you do”，也能按 “Write a story” 写出完整故事。截图中的 6 项连贯性
> 检查 6/6（50M 版 2/6），47 项记忆压测 47/47（50M 版 34/47），更新后的 39 项
> 常设检查 39/39。详细说明见 [finetune/README.md](finetune/README.md)。
> 它已作为独立 Release
> [Milltron-0.5B-V2](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-0.5B-V2)
> 发布；原来的 `Milltron-50M-1.1-test` Release 和它的附件都保持不变。

## Milltron-0.5B-V2 实验版

- **参数**：494,032,768（约 0.5B），基础模型为 Qwen2.5-0.5B-Instruct（Apache-2.0）。
- **方式**：在冻结底座上做 LoRA（r=16，8,798,208 个可训练参数）微调，再合并 LoRA；
  不是从零训练，也不是 50M 架构的放大版。
- **数据**：Qwen2.5 的原始预训练数据之外，微调使用 Alpaca、本仓库合成对话、
  真实名字/偏好记忆任务和人工安全/能力/限制说明。
- **发布位置**：独立 Release `Milltron-0.5B-V2` 提供 deploy zip、合并权重和
  LoRA 适配器。本地合并目录 `checkpoints/Milltron-0.5B-V2/` 约 953 MB，权重
  文件不进入 Git 历史，也没有进入 `Milltron-50M-1.1-test` 的 Release 附件。

| 检查 | 50M v1 | Milltron-0.5B-V2 |
|---|---:|---:|
| 截图相关的连贯性检查 | 2/6 | **6/6** |
| 47 项记忆压力测试 | 34/47 | **47/47** |
| 旧 39 项常设检查 | 36/39 | **38/39** |
| 更新型号规模断言后的 39 项 | — | **39/39** |

旧 39 项检查中唯一失败的是 `identity-size`：它仍然要求模型回答“50 million parameters”。
Milltron-0.5B-V2 已正确回答“约 500 million parameters”，因此 `data/eval_cases_v2.jsonl`
只把这一项改成了 0.5B 的预期，其余检查不变。

本地运行（需要 transformers/peft）：

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2 --prompt "What can you do"
```

完整训练与评测命令见 [finetune/README.md](finetune/README.md)。

## 快速开始

除 Windows 便携版外，需要 Python 3.10+、能安装 PyTorch。没有 GPU 也能用 CPU
运行；有 Apple Silicon MPS 或 NVIDIA CUDA 时会自动使用。仓库当前是私有仓库，
下载前需要登录有访问权限的 GitHub 账号。

[Milltron-50M-1.1-test Release](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
仍提供两个 50M 部署附件（0.5B V2 的附件在上面的独立 Release）：

- `Milltron-50M-1.1-test-deploy.zip`：macOS/Linux 部署包（需要系统已安装 Python）。
- `Milltron-50M-1.1-test-windows-x64.zip`：Windows 10/11 64 位便携版，已捆绑
  Python 3.12.10、PyTorch 2.16.0 CPU、tokenizers、numpy 和全部依赖，不需要安装
  Python。

### macOS 安装（从 Releases 下载）

1. 如尚未安装 Python，从 <https://www.python.org/downloads/macos/> 安装
   Python 3.10 或更新版本，并在「终端」运行 `python3 --version` 确认。
2. 打开 [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   页面，下载 `Milltron-50M-1.1-test-deploy.zip` 并解压。进入解压后的
   `Milltron-50M-1.1-test` 文件夹（里面应能看到 `README.md` 和 `checkpoints`）。
3. 打开「终端」进入该目录并启动一键脚本（下面路径换成你的实际解压位置）：

   ```bash
   cd ~/Downloads/Milltron-50M-1.1-test
   chmod +x install_and_chat.command
   ./install_and_chat.command
   ```

   也可以在 Finder 中双击 `install_and_chat.command`。如果 macOS 提示
   “无法验证开发者”，请右键该文件选择「打开」，或到
   「系统设置 → 隐私与安全性」点「仍要打开」。
4. 第一次运行会创建 `.venv`、联网安装依赖并启动聊天。以后再启动时运行：

   ```bash
   ./start_chat.command
   ```

### Windows 安装（便携版，推荐，无需安装 Python）

1. 打开 [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   页面，下载 `Milltron-50M-1.1-test-windows-x64.zip`，右键选择「全部解压缩」。
2. 进入解压后的 `Milltron-50M-1.1-test-windows-x64` 文件夹，双击
   `start_milltron.bat`。
3. 等几秒后出现 `You:` 提示即可输入英文问题；输入 `/exit` 退出。这个版本
   自带 Python 和依赖，不需要联网安装，也不需要管理员权限。

如果 Windows 提示“Windows 已保护你的电脑”，点「更多信息 → 仍要运行」。
如果双击后闪退，可以右键 `start_milltron.bat` 选择「在终端中运行」查看错误。
也可以在同一个文件夹打开 PowerShell 后手动启动：

```powershell
.\python\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
```

### Windows 手动安装（可选，使用系统 Python）

1. 从 <https://www.python.org/downloads/windows/> 安装 Python 3.10 或更新
   版本。安装时勾选 **Add python.exe to PATH**；打开 PowerShell 运行
   `py -3 --version` 确认安装成功。
2. 打开 [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   页面，下载同一个 `Milltron-50M-1.1-test-deploy.zip`，右键选择「全部解压缩」。
   进入解压后包含 `README.md` 和 `checkpoints` 的
   `Milltron-50M-1.1-test` 文件夹。
3. 在文件夹空白处按住 Shift 右键，选择「在终端中打开」（或打开 PowerShell
   并用 `cd` 进入该目录），然后依次运行：

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
   ```

   如果系统没有 `py` 命令，请把 `py -3` 换成 `python` 或 `python3`。如果
   PowerShell 阻止激活虚拟环境，可以不用激活，直接运行上面的
   `.\.venv\Scripts\python.exe` 命令（如需激活，可先在当前窗口运行
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`，再运行
   `.\.venv\Scripts\Activate.ps1`）。
4. 以后要再次启动，在同一个文件夹中运行：

   ```powershell
   .\.venv\Scripts\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
   ```

   这个手动方式没有一键脚本；如果不想自己安装 Python，请使用上面的 Windows
   便携版。

### 从源码克隆安装

如果已经配置好 Git 和 Python，也可以直接克隆仓库：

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
`https://github.com/alex34867/Milltron-50m-v1-test.git` 克隆。下载过 Release
部署包的用户不需要再克隆；直接按上面的 macOS/Windows 教程操作即可。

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
在 macOS/Linux 下，手动创建好 `.venv` 后也可以运行仓库里的
`./start_chat.command`；`./install_and_chat.command` 会先安装依赖再启动。

## 示例对话

下面是对 50M v1 最终 checkpoint 的实际贪心解码结果（`temperature=0`）：

```text
You: Hi! My name is Alex.
Milltron: Nice to meet you, Alex! I'm Milltron.
You: What's my name?
Milltron: Your name is Alex.
You: Tell me a joke.
Milltron: Sure! Why did the scarecrow win an award? Because he was outstanding in his field!
You: Thanks!
Milltron: You're welcome!
```

记忆增强后，它也能在几个不相关的问题之后准确复述上下文里的名字：

```text
You: Hi, my name is Thalia.
Milltron: Hello Thalia, I'm Milltron. It's nice to meet you!
You: What is the capital of Japan?
Milltron: The capital of Japan is Tokyo.
You: Tell me a fun fact.
Milltron: Octopuses have three hearts and blue blood.
You: What is my name?
Milltron: Your name is Thalia.
```

一些单轮实际输出：

| 输入 | Milltron 的回复 |
|---|---|
| What's your name? | I'm Milltron, a small English chat model. Nice to meet you! |
| What's the capital of France? | The capital of France is Paris. |
| What is 13 + 6? | 13 + 6 = 19. |
| I feel sad today. | That sounds hard. You don't have to carry it alone. What's on your mind? |
| What's the weather like? | I don't know the weather. I can't see outside or go online. |

## 模型结构

以下是 50M v1 的结构：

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
| 上下文窗口 | `max_seq_len = 512`；基础/聚焦训练 128 tokens，记忆 SFT 训练 384 tokens |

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

以下是 50M v1 的训练设置；Milltron-0.5B-V2 见 [finetune/README.md](finetune/README.md)。

训练语料是英文，混合了以下来源：

- **合成对话**（`chatlm/synthetic.py`）：问候、身份/能力说明、常识问答、简单
  算术、情绪回应、笑话、安全和多轮短对话，也包含“记住名字/偏好”的小任务。
- **DailyDialog**（英文日常对话，官方 train/validation）：清洗、去空格分词、
  过滤少量不适当内容后切成短窗口；验证集不参与训练。
- 训练包括基础对话训练、聚焦 SFT、两轮名称身份适配，以及记忆增强阶段。
  最终权重路径是：
  1. 原始四阶段：2,150 步，4,403,200 个训练 token，训练长度 128；
  2. 记忆格式适应：250 步，768,000 个 token，训练长度 384；
  3. 复制课程：1,600 步，4,915,200 个 token，训练长度 384；
  4. 自然名字/偏好词强化：950 步，2,918,400 个 token，训练长度 384；
  5. 算术、身份与普通对话复习：300 步，921,600 个 token，训练长度 384。

  合计 5,250 个优化步、13,926,400 个训练 token。记忆阶段使用 batch 2 ×
  seq 384 × 4 次梯度累积（每步 3,072 个 token）。

记忆增强的生成器在 `chatlm/memory_tasks.py`，数据构建入口是
`chatlm/build_memory_data.py`。复制课程使用随机字母名字和随机词、同轮复制、
直接复读、延迟回忆、多事实和改名等任务，让模型不能靠“常见名字/常见偏好”的
先验去猜答案；自然名字/偏好词强化阶段再换回 4,000 个真实英文名字和自然词。
最后的复习阶段混入记忆、算术、身份和普通对话回放，避免能力遗忘。

训练数据缓存（`data/` 下除评测用例外）、中间 checkpoint 和 `.venv` 没有提交
到 Git，以免仓库过大；只提交最终 checkpoint。基础训练所需的数据构建代码和
配置都在仓库里，可以按需重新生成数据并从零训练：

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

# 记忆增强的复制课程数据；配置见 configs/*memory*.json
python -m chatlm.build_memory_data \
  --config configs/milltron-50m-v1-test.json --out data/memory_copy \
  --curriculum copy --seq-len 384 \
  --memory-train 24000 --replay-train 4000 --seed 7001

python -m chatlm.train \
  --config configs/milltron-50m-v1-test-memory-copy.json --data data/memory_copy \
  --out checkpoints/milltron-memory-copy.pt \
  --init-from checkpoints/milltron-sft.best.pt
```

当前生成器已经直接使用自称 Milltron 的数据。更多训练配置（`*-identity.json`、
`*-selfname.json`、`*-memory-*.json` 等）保留在 `configs/` 中供参考；从头
训练通常不需要改名阶段。自然名字强化和复习混合使用了额外的本地名字词表和
构建脚本，未随数据缓存提交。重新训练得到的是新模型权重，数值不会与交付
checkpoint 逐位相同。

## 评测结果

50M v1（记忆增强后）checkpoint 的记录：

- `reports/evaluation.json`：混合验证 loss 4.8467，困惑度 127.32，token 准确率
  43.84%（149,662 个目标 token）；39 项手写留出检查通过 **36/39**。
- `reports/evaluation-memory.json`：47 项新增记忆压力测试通过 **34/47**。
- `reports/evaluation-memory-validation.json`：记忆/复习混合验证集 loss
  0.0883，困惑度 1.09，token 准确率 95.94%（21,876 个目标 token）。

记忆增强前后对比（基线报告保留在 `reports/evaluation-prememory.json` 和
`reports/evaluation-memory-baseline.json`）：

| 指标 | 记忆增强前 | 记忆增强后 |
|---|---:|---:|
| 39 项常设检查 | 31/39 | **36/39** |
| 其中：留出名字/偏好记忆 | 1/8 | **7/8** |
| 47 项新增记忆压力测试 | 0/47 | **34/47** |
| 混合验证 loss | 4.0061 | 4.8467 |
| 混合验证 token 准确率 | 46.61% | 43.84% |

混合验证 loss 变高，是记忆专项 SFT 改变了训练目标分布的结果；固定的 39 项
手写检查通过数从 31 提高到 36。代价是算术从 3/4 变为 2/4；其余类别没有
下降。47 项新增测试包括全新的名字、颜色/食物/爱好/不喜欢的事物，以及干扰
问答之后的中距离和长距离回忆、多事实和改名。

分类通过数（39 项人工检查，也用于选择最终 checkpoint）：

| 类别 | 通过 | 类别 | 通过 |
|---|---:|---|---:|
| 闲聊/笑话 | 3/3 | 身份 | 6/6 |
| 情绪回应 | 3/3 | 限制/不知道 | 5/5 |
| 简单事实 | 6/6 | 算术 | 2/4 |
| 建议/帮助 | 2/2 | 记忆（留出名字/偏好） | 7/8 |
| 安全回复 | 2/2 | **合计** | **36/39** |

评测文件在 `reports/`。检查采用关键词/长度规则并人工看过输出，只衡量有限
场景。也可以用仓库里的评测用例重新跑：

```bash
python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_cases.jsonl --skip-validation

python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_memory.jsonl --skip-validation
```

## 已知限制

以下是 50M v1 的限制（0.5B v2 的说明见 [finetune/README.md](finetune/README.md)）：

- **能力有限：** 约 5000 万参数、最终权重路径共 13.93M 个训练 token；
  学到的是浅层对话模式，不是通用推理器。训练中未出现的问题很可能答不好。
- **会犯错：** 事实、算术和英文语法都可能出错；回答听起来自信不代表正确。
- **记忆仍然有限，不是持久记忆：** 只在当前会话的上下文里生效（推理上限
  512 tokens，记忆 SFT 训练长度 384 tokens）；`/reset`、退出程序或长对话
  溢出上下文后会丢失。它现在能把对话中给出的名字/偏好保留几轮，但仍有
  错答：8 个常设留出记忆检查对 7 个，47 个更难的压力用例对 34 个。算术
  也只有 2/4 道留出题正确；不能把“记住”当作可靠功能。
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
- **英文名字词表**（仅用于记忆强化的自然名字数据）：Moby Word List,
  Project Gutenberg eBook 3201，<https://www.gutenberg.org/ebooks/3201>。
- **Qwen2.5-0.5B-Instruct**（Milltron-0.5B-V2 的底座）：Alibaba Qwen，Apache-2.0；
  <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>。
- **Alpaca 指令数据**（Milltron-0.5B-V2 的通用指令微调数据）：Stanford Alpaca，
  CC BY-NC 4.0；<https://github.com/tatsu-lab/stanford_alpaca>。与 DailyDialog
  一样，数据只允许非商业使用。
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
  memory_tasks.py     上下文名字/偏好记忆任务生成器
  build_memory_data.py 记忆专用 SFT 数据打包入口
  finetune/           Milltron-0.5B-V2 的 Qwen LoRA 数据、训练、评估和聊天入口
  train.py            AdamW、cosine 学习率、验证与 checkpoint
  checkpoint.py       单文件 checkpoint（权重 + 配置 + 分词器）
  chat.py             交互式终端聊天
  evaluate.py         验证集 loss + 留出对话评测
configs/              模型与各训练阶段配置
data/eval_cases.jsonl 留出评测对话（关键词检查）
data/eval_memory.jsonl 47 项记忆压力测试
data/eval_cases_v2.jsonl Milltron-0.5B-V2 的 39 项常设检查
data/eval_coherence.jsonl 6 项图文反馈相关连贯性检查
checkpoints/milltron-50m-v1-test.best.pt  最终权重
reports/              最终评测报告
windows_portable/     Windows x64 便携版构建脚本、启动批处理与说明
tests/                单元测试
start_chat.command    macOS/Linux 启动脚本（需要先建好 .venv）
install_and_chat.command  macOS/Linux 一键创建 .venv、安装依赖并启动
```

## 测试

```bash
python -m pytest -q
```

测试覆盖：50M 配置的精确参数量、输出形状、未来 token 不泄漏、KV cache 与
完整前向数值一致、对话标签对齐与截断、分词器往返、checkpoint 往返、生成
参数、记忆任务生成等，共 22 项。开发环境版本：Python 3.15.2、PyTorch 2.16.0、tokenizers
0.22.2；`requirements.txt` 把 tokenizers 固定在 `<1.0`（1.0 移除了这里用到的
trainer API）。
