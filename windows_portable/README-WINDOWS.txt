Milltron-50M-1.1-test — Windows x64 便携版
==========================================

这个压缩包已经捆绑：
  - Python 3.12.10（64 位 embeddable 运行时）
  - PyTorch 2.16.0 CPU
  - tokenizers、numpy 及其依赖
  - Milltron 最终权重和源码

无需安装 Python，也无需联网下载依赖。要求 Windows 10/11 64 位。

使用方法
--------
1. 把 zip 全部解压到一个文件夹（不要只把 .bat 拖出来）。
2. 双击本文件夹里的 start_milltron.bat。
3. 等几秒，看到 "You:" 提示后输入英文问题并按回车。
   输入 /exit 可以退出。

示例：
  You: What's your name?
  Milltron: I'm Milltron, a small English chat model. Nice to meet you!

如果 Windows SmartScreen 提示“Windows 已保护你的电脑”，点“更多信息”→“仍要运行”。
如果双击后闪退，可右键 start_milltron.bat，选择“在终端中运行”查看错误信息。

也可以在 PowerShell 中手动启动（在解压目录执行）：
  .\python\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt

说明：此便携版使用 CPU 版 PyTorch；模型需要约 100 MB 权重，解压后占用约 1 GB。
更多信息见同目录的 README.md。
