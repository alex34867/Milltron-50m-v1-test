# Milltron-50M-1.1-test

这是记忆增强后的最新 Milltron 50M 对话模型发布包。项目内部名称仍是
`Milltron 50m-v1-test`，本次 GitHub Release 的版本标识是
`Milltron-50M-1.1-test`。

## 主要更新

- 新增上下文名字/偏好记忆：同一会话中给出一个名字或喜好，经过几个无关问题后
  仍能准确复述。记忆 SFT 训练长度从 128 tokens 提高到 384 tokens。
- 39 项常设检查：31/39 → **36/39**。
- 其中 8 项留出名字/偏好记忆：1/8 → **7/8**。
- 47 项新增记忆压力测试：0/47 → **34/47**。
- 仍自称 **Milltron**，参数量 49,994,240，模型结构不变。

记忆训练使用随机字母名字/词的复制课程，之后用真实英文名字和自然偏好词强化，
最后混入算术、身份和普通对话回放。

## 发布文件

- `Milltron-50M-1.1-test-deploy.zip`：完整可移植部署包，包含源码、配置、评测、
  README、一键启动脚本和最终 checkpoint。解压后即可使用。
- `Milltron-50M-1.1-test-windows-x64.zip`：Windows 10/11 64 位便携版，已捆绑
  Python 3.12.10、PyTorch 2.16.0 CPU、tokenizers、numpy 和全部依赖。解压后
  双击 `start_milltron.bat`，不需要安装 Python，也不需要联网下载依赖。
- `Milltron-50M-1.1-test.best.pt`：仅最终权重（约 100 MB），已有源码环境的
  用户可以只下载这个文件。
- `SHA256SUMS.txt`：以上文件的 SHA-256 校验和。

## 快速开始（macOS / Linux）

1. 下载并解压 `Milltron-50M-1.1-test-deploy.zip`。
2. 进入解压出的 `Milltron-50M-1.1-test` 目录。
3. 首次运行：

   ```bash
   chmod +x install_and_chat.command
   ./install_and_chat.command
   ```

   脚本会创建 `.venv`、安装 `requirements.txt` 并启动聊天。第一次安装需要联网
   下载 PyTorch，可能耗时数分钟。之后也可以直接运行 `./start_chat.command`。

也可以手动安装：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m chatlm.chat --checkpoint checkpoints/milltron-50m-v1-test.best.pt
```

CPU、Apple Silicon MPS 和 NVIDIA CUDA 会自动选择；没有 GPU 也能运行。

## Windows 便携版（无需安装 Python）

1. 下载并全部解压 `Milltron-50M-1.1-test-windows-x64.zip`。
2. 进入解压出的 `Milltron-50M-1.1-test-windows-x64` 文件夹。
3. 双击 `start_milltron.bat`，等几秒出现 `You:` 后输入英文问题，`/exit` 退出。

如果 Windows 提示“Windows 已保护你的电脑”，点「更多信息 → 仍要运行」。这个
便携版要求 Windows 10/11 64 位，使用 CPU 版 PyTorch；首次启动只读取本地文件。
更详细的说明在便携包内的 `README-WINDOWS.txt` 和 README 的「快速开始」。

## 验证

在仓库根目录执行：

```bash
python -m pytest -q
python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_cases.jsonl --skip-validation
python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_memory.jsonl --skip-validation
```

期望看到 22 项测试全部通过、39 项常设检查通过 36 项、47 项记忆压力测试通过
34 项。详细报告在 `reports/`。

## 已知限制

这是约 5000 万参数、教学/实验性质的小模型，不是通用聊天助手。记忆只在当前
512-token 上下文内有效，不是持久记忆；47 项压力测试仍有 13 项未通过，算术
常设检查为 2/4。混合验证 loss 因记忆专项 SFT 从 4.0061 升至 4.8467，但固定
39 项行为检查从 31/39 提升到了 36/39。

## 许可

源代码为 MIT 许可。模型训练使用了具有 CC BY-NC-SA 4.0 许可的 DailyDialog
数据，该 checkpoint 应视为仅供个人学习、研究和非商业用途；详见 README 的
“数据来源与许可”一节。
