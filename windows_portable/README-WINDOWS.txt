Milltron-50M-1.1-test — Windows x64 portable version
==========================================

This archive already bundles:
  - Python 3.12.10 (64-bit embeddable runtime)
  - PyTorch 2.16.0 CPU
  - tokenizers, numpy, and their dependencies
  - The final Milltron weights and source code

No Python installation or network download of dependencies is required. Requires 64-bit Windows 10/11.

How to use
----------
1. Extract the whole zip into a folder (do not drag out just the .bat file).
2. Double-click start_milltron.bat in this folder.
3. Wait a few seconds, then enter an English question after the "You:" prompt and press Enter.
   Enter /exit to quit.

Example:
  You: What's your name?
  Milltron: I'm Milltron, a small English chat model. Nice to meet you!

If Windows SmartScreen says "Windows protected your PC", click "More info" → "Run anyway".
If the window closes immediately after double-clicking, right-click start_milltron.bat and choose "Open in Terminal" to see the error message.

You can also start it manually in PowerShell (run this from the extracted directory):
  .\python\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt

Note: This portable version uses CPU PyTorch; the model needs about 100 MB of weights and about 1 GB after extraction.
More information is in README.md in the same directory.
