# Milltron 50m-v1-test

A small English conversation model trained from scratch with Python + PyTorch.
In conversation it calls itself **Milltron**, and `Milltron 50m-v1-test` is the
full project/version name.

- **Parameters:** 49,994,240 (about 50M; the token embedding and output layer share weights)
- **Architecture:** 14-layer × 512-dimensional decoder-only Transformer, 8 attention heads, SwiGLU, RoPE, RMSNorm
- **Vocabulary:** 4,096-token byte-level BPE (including 6 special tokens)
- **Context:** inference limit 512 tokens; memory SFT training length 384 tokens (128 for the base/focus stages)
- **Weights:** `checkpoints/milltron-50m-v1-test.best.pt` (about 100 MB)
- **Capabilities:** simple English chit-chat, self-introduction, common facts, a little arithmetic, emotional responses, simple jokes, limitation notices, and in-conversation name/preference memory

> This is a teaching/experimental 50M small model, not a general chat assistant.
> Please read [Known limitations](#known-limitations) first.

> **2026-12-28 update — Milltron-0.5B-V2 (new release)**: To address the 50M
> version going off-topic and being incoherent, we added a 0.5B version (LoRA
> fine-tuning based on Qwen2.5-0.5B-Instruct). It now answers "What can you do"
> directly and writes a complete story when asked "Write a story". The 6
> coherence checks from the screenshot are 6/6 (2/6 for the 50M version), the
> 47 memory stress tests are 47/47 (34/47 for the 50M version), and the updated
> 39 standard checks are 39/39. See [finetune/README.md](finetune/README.md)
> for details. It has been published as a standalone Release
> [Milltron-0.5B-V2](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-0.5B-V2);
> the original `Milltron-50M-1.1-test` Release and its assets remain unchanged.

## Milltron-0.5B-V2 experimental version

- **Parameters**: 494,032,768 (about 0.5B); the base model is Qwen2.5-0.5B-Instruct (Apache-2.0).
- **Method**: LoRA fine-tuning on the frozen base (r=16, 8,798,208 trainable parameters), then merging the LoRA;
  it was not trained from scratch and is not a scaled-up version of the 50M architecture.
- **Data**: In addition to Qwen2.5's original pretraining data, fine-tuning uses Alpaca, synthetic dialogues from this repository,
  real name/preference memory tasks, and handwritten safety/capability/limitation descriptions.
- **Release location**: the standalone Release `Milltron-0.5B-V2` provides the deploy zip, merged weights, and
  LoRA adapter. The local merged directory `checkpoints/Milltron-0.5B-V2/` is about 953 MB; the weight
  files are not in Git history and are not in the `Milltron-50M-1.1-test` Release assets.

| Check | 50M v1 | Milltron-0.5B-V2 |
|---|---:|---:|
| Coherence checks related to the screenshot | 2/6 | **6/6** |
| 47 memory stress tests | 34/47 | **47/47** |
| Original 39 standard checks | 36/39 | **38/39** |
| 39 checks after updating the model-size assertion | — | **39/39** |

The only failure in the original 39 checks is `identity-size`: it still requires the model to answer
"50 million parameters". Milltron-0.5B-V2 correctly answers "about 500 million parameters", so
`data/eval_cases_v2.jsonl` changes only this one expectation to the 0.5B value; all other checks
are unchanged.

Local run (requires transformers/peft):

```bash
python -m finetune.qwen_chat \
  --model checkpoints/Milltron-0.5B-V2 --prompt "What can you do"
```

See [finetune/README.md](finetune/README.md) for the full training and evaluation commands.

## Quick start

Except for the Windows portable version, this requires Python 3.10+ and the ability to install
PyTorch. It can run on CPU without a GPU; with Apple Silicon MPS or NVIDIA CUDA, the GPU is used
automatically. The repository is currently private; sign in to a GitHub account with access before
downloading.

The [Milltron-50M-1.1-test Release](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
still provides two 50M deployment assets (the 0.5B V2 assets are in the standalone Release above):

- `Milltron-50M-1.1-test-deploy.zip`: macOS/Linux deployment package (requires Python already installed on the system).
- `Milltron-50M-1.1-test-windows-x64.zip`: Windows 10/11 64-bit portable version, bundled with
  Python 3.12.10, PyTorch 2.16.0 CPU, tokenizers, numpy, and all dependencies. No Python installation is
  needed.

### macOS installation (from Releases)

1. If Python is not already installed, install Python 3.10 or later from
   <https://www.python.org/downloads/macos/> and confirm by running `python3 --version` in Terminal.
2. Open the [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   page, download `Milltron-50M-1.1-test-deploy.zip`, and extract it. Enter the extracted
   `Milltron-50M-1.1-test` folder (you should see `README.md` and `checkpoints`).
3. Open Terminal, enter that directory, and launch the one-step script (replace the path below with
   your actual extraction location):

   ```bash
   cd ~/Downloads/Milltron-50M-1.1-test
   chmod +x install_and_chat.command
   ./install_and_chat.command
   ```

   You can also double-click `install_and_chat.command` in Finder. If macOS says
   "cannot verify the developer", right-click the file and choose "Open", or go to
   "System Settings → Privacy & Security" and click "Open Anyway".
4. The first run creates `.venv`, installs dependencies from the network, and starts the chat.
   To start it again later, run:

   ```bash
   ./start_chat.command
   ```

### Windows installation (portable version, recommended, no Python installation needed)

1. Open the [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   page, download `Milltron-50M-1.1-test-windows-x64.zip`, right-click it, and choose "Extract All".
2. Enter the extracted `Milltron-50M-1.1-test-windows-x64` folder and double-click
   `start_milltron.bat`.
3. Wait a few seconds for the `You:` prompt, then type an English question. Enter `/exit` to quit.
   This version includes Python and its dependencies; it requires no network installation and no
   administrator rights.

If Windows says "Windows protected your PC", click "More info → Run anyway".
If the window closes immediately after double-clicking, right-click `start_milltron.bat` and choose
"Open in Terminal" to see the error. You can also open PowerShell in the same folder and start it
manually:

```powershell
.\python\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
```

### Windows manual installation (optional, using system Python)

1. Install Python 3.10 or later from <https://www.python.org/downloads/windows/>. During
   installation, check **Add python.exe to PATH**; open PowerShell and run
   `py -3 --version` to confirm success.
2. Open the [GitHub Releases](https://github.com/alex34867/Milltron-50m-v1-test/releases/tag/Milltron-50M-1.1-test)
   page, download the same `Milltron-50M-1.1-test-deploy.zip`, right-click it, and choose "Extract All".
   Enter the extracted `Milltron-50M-1.1-test` folder containing `README.md` and `checkpoints`.
3. Hold Shift and right-click in an empty area of the folder, choose "Open in Terminal" (or open
   PowerShell and use `cd` to enter the folder), then run in order:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
   ```

   If the system has no `py` command, replace `py -3` with `python` or `python3`. If PowerShell
   blocks virtual-environment activation, skip activation and run the `.\.venv\Scripts\python.exe`
   commands above directly (to activate, first run
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current window, then run
   `.\.venv\Scripts\Activate.ps1`).
4. To start it again later, run this in the same folder:

   ```powershell
   .\.venv\Scripts\python.exe -m chatlm.chat --checkpoint checkpoints\milltron-50m-v1-test.best.pt
   ```

   This manual method has no one-click script; if you do not want to install Python yourself, use the
   Windows portable version above.

### Install by cloning the source

If Git and Python are already configured, you can also clone the repository directly:

```bash
git clone git@github.com:alex34867/Milltron-50m-v1-test.git
cd Milltron-50m-v1-test

python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python -m chatlm.chat --checkpoint checkpoints/milltron-50m-v1-test.best.pt
```

The activation command in Windows PowerShell is `.venv\Scripts\Activate.ps1`. If the repository has
been made public, you can also clone with the HTTPS address
`https://github.com/alex34867/Milltron-50m-v1-test.git`. Users who downloaded the Release deployment
package do not need to clone; follow the macOS/Windows tutorial above instead.

Editable installation is also available:

```bash
python -m pip install -e .
milltron-chat
```

Ask one question and exit:

```bash
python -m chatlm.chat \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --prompt "What's your name?" --temperature 0
```

Interactive commands: `/help`, `/reset`, `/temp <value>` (0 means greedy decoding), `/exit`.
On macOS/Linux, after creating `.venv` manually you can also run `./start_chat.command` from the
repository; `./install_and_chat.command` installs dependencies before starting.

## Example conversation

Below are actual greedy-decoding results from the 50M v1 final checkpoint (`temperature=0`):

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

After memory enhancement, it can also accurately repeat a name from the context after a few unrelated
questions:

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

Some actual single-turn outputs:

| Input | Milltron's reply |
|---|---|
| What's your name? | I'm Milltron, a small English chat model. Nice to meet you! |
| What's the capital of France? | The capital of France is Paris. |
| What is 13 + 6? | 13 + 6 = 19. |
| I feel sad today. | That sounds hard. You don't have to carry it alone. What's on your mind? |
| What's the weather like? | I don't know the weather. I can't see outside or go online. |

## Model architecture

The following is the structure of the 50M v1:

`chatlm/model.py` implements a LLaMA-style decoder-only Transformer:

| Component | Configuration |
|---|---|
| Token embedding | 4,096 × 512, shared with `lm_head` |
| Transformer blocks | 14 layers |
| Attention | 8 query heads, four bias-free `q/k/v/o` linear layers, head dimension 64 |
| Position encoding | RoPE, `theta = 10000` |
| MLP | SwiGLU: `down(silu(gate(x)) * up(x))`, hidden width 1,544 |
| Normalization | Pre-norm RMSNorm (two per block, one final) |
| Regularization | dropout 0 |
| Context window | `max_seq_len = 512`; base/focus training 128 tokens, memory SFT training 384 tokens |

Parameter count:

```text
embedding: 4096 × 512 = 2,097,152
per layer: 4 × 512² + 3 × 512 × 1544 + 2 × 512 = 3,421,184
14 layers: 47,896,576
final RMSNorm: 512
total: 49,994,240
```

Only 5,760 parameters away from 50,000,000 (0.0115% fewer).

Conversation format:

```text
<|bos|><|user|>...<|eos|><|assistant|>...<|eos|><|user|>...<|eos|><|assistant|>
```

During training, cross-entropy is computed only on assistant replies (and the closing `<|eos|>`);
labels for user content, role tokens, and padding are `-100`. Generation is ordinary autoregressive
next-token prediction with a KV cache; it stops on `<|eos|>` or structural tokens. When the context
exceeds the budget, the earliest conversation turn is dropped first.

The checkpoint is a single file containing fp16 weights, model configuration, the BPE tokenizer, and
training metadata. On load it creates an fp32 model and selects a device in CUDA → MPS → CPU order
by default.

## Data and training

The following are the 50M v1 training settings; see [finetune/README.md](finetune/README.md) for
Milltron-0.5B-V2.

The training corpus is English and mixes the following sources:

- **Synthetic dialogue** (`chatlm/synthetic.py`): greetings, identity/capability descriptions,
  common-sense Q&A, simple arithmetic, emotional responses, jokes, safety, and short multi-turn
  conversations, as well as small "remember name/preference" tasks.
- **DailyDialog** (English daily conversation, official train/validation): cleaned, whitespace-stripped
  tokenization, a small amount of inappropriate content filtered, then cut into short windows; the
  validation set is not used for training.
- Training includes base conversation training, focused SFT, two rounds of name/identity adaptation, and memory enhancement stages.
  The final weight path is:
  1. Original four stages: 2,150 steps, 4,403,200 training tokens, training length 128;
  2. Memory format adaptation: 250 steps, 768,000 tokens, training length 384;
  3. Copy curriculum: 1,600 steps, 4,915,200 tokens, training length 384;
  4. Natural name/preference-word reinforcement: 950 steps, 2,918,400 tokens, training length 384;
  5. Arithmetic, identity, and general conversation review: 300 steps, 921,600 tokens, training length 384.

  Total: 5,250 optimization steps and 13,926,400 training tokens. The memory stages use batch 2 ×
  seq 384 × 4 gradient accumulation (3,072 tokens per step).

The memory-enhancement generator is in `chatlm/memory_tasks.py`, and the data-building entry point is
`chatlm/build_memory_data.py`. The copy curriculum uses random-letter names and random words,
same-turn copying, direct repetition, delayed recall, multi-fact and name-change tasks so the model
cannot guess the answer from "common name/common preference" priors; the natural name/preference-word
reinforcement stage then switches back to 4,000 real English names and natural words. The final
review stage mixes memory, arithmetic, identity, and general conversation replay to avoid forgetting
abilities.

Training data caches (everything under `data/` except the evaluation cases), intermediate checkpoints,
and `.venv` are not committed to Git to keep the repository small; only the final checkpoints are
committed. The data-building code and configs needed for base training are in the repository; you can
regenerate the data and train from scratch as needed:

```bash
# If DailyDialog is unavailable, add --no-dailydialog to use synthetic dialogue only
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

# Memory-enhancement copy-curriculum data; see configs/*memory*.json
python -m chatlm.build_memory_data \
  --config configs/milltron-50m-v1-test.json --out data/memory_copy \
  --curriculum copy --seq-len 384 \
  --memory-train 24000 --replay-train 4000 --seed 7001

python -m chatlm.train \
  --config configs/milltron-50m-v1-test-memory-copy.json --data data/memory_copy \
  --out checkpoints/milltron-memory-copy.pt \
  --init-from checkpoints/milltron-sft.best.pt
```

The current generator already uses data that calls itself Milltron. More training configs
(`*-identity.json`, `*-selfname.json`, `*-memory-*.json`, etc.) are kept in `configs/` for reference;
training from scratch usually does not need the rename stage. The natural-name reinforcement and
review mix used additional local name vocabulary and build scripts that were not committed with the
data caches. Retraining produces new model weights; the numbers will not be bit-for-bit identical to
the delivered checkpoint.

## Evaluation results

Records for the 50M v1 (memory-enhanced) checkpoint:

- `reports/evaluation.json`: mixed validation loss 4.8467, perplexity 127.32, token accuracy
  43.84% (149,662 target tokens); **36/39** passed on the 39 handwritten held-out checks.
- `reports/evaluation-memory.json`: **34/47** on the 47 new memory stress tests.
- `reports/evaluation-memory-validation.json`: memory/review mixed validation set loss
  0.0883, perplexity 1.09, token accuracy 95.94% (21,876 target tokens).

Comparison before and after memory enhancement (baseline reports are kept in
`reports/evaluation-prememory.json` and `reports/evaluation-memory-baseline.json`):

| Metric | Before memory enhancement | After memory enhancement |
|---|---:|---:|
| 39 standard checks | 31/39 | **36/39** |
| of which: held-out name/preference memory | 1/8 | **7/8** |
| 47 new memory stress tests | 0/47 | **34/47** |
| Mixed validation loss | 4.0061 | 4.8467 |
| Mixed validation token accuracy | 46.61% | 43.84% |

The mixed validation loss rose because the memory-specific SFT changed the training target
distribution; the pass count on the fixed 39 handwritten checks rose from 31 to 36. The cost is
arithmetic falling from 3/4 to 2/4; no other category declined. The 47 new tests include completely
new names, colors/foods/hobbies/dislikes, plus medium- and long-range recall after distractor Q&A,
multi-fact recall, and name changes.

Pass counts by category (39 manual checks, also used to select the final checkpoint):

| Category | Passed | Category | Passed |
|---|---:|---|---:|
| Chit-chat/jokes | 3/3 | Identity | 6/6 |
| Emotional responses | 3/3 | Limits/unknowns | 5/5 |
| Simple facts | 6/6 | Arithmetic | 2/4 |
| Advice/help | 2/2 | Memory (held-out names/preferences) | 7/8 |
| Safety replies | 2/2 | **Total** | **36/39** |

Evaluation files are in `reports/`. The checks use keyword/length rules and were reviewed manually;
they measure only limited scenarios. You can also rerun the evaluation cases in the repository:

```bash
python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_cases.jsonl --skip-validation

python -m chatlm.evaluate \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt \
  --cases data/eval_memory.jsonl --skip-validation
```

## Known limitations

The following are the limitations of the 50M v1 (for 0.5B V2, see [finetune/README.md](finetune/README.md)):

- **Limited capability:** about 50 million parameters, with 13.93M training tokens along the final
  weight path; it learns shallow conversation patterns, not a general reasoner. Questions unseen in
  training will likely get poor answers.
- **It can make mistakes:** facts, arithmetic, and English grammar may be wrong; a confident-sounding
  answer is not necessarily correct.
- **Memory is still limited and not persistent:** it works only within the current session's context
  (inference limit 512 tokens, memory SFT training length 384 tokens); `/reset`, quitting the program,
  or a long conversation overflowing the context will lose it. It can now retain a name/preference
  shared in the conversation for a few turns, but still makes errors: 7 of 8 regular held-out memory
  checks pass, and 34 of 47 harder stress cases pass. Arithmetic is also correct on only 2/4 held-out
  problems; do not treat "remember" as a reliable feature.
- **No real-time information:** it cannot go online, see images, hear audio, or read a real clock;
  no live weather, time, news, or sports results.
- **No real feelings or consciousness:** it is only a next-token prediction program and should not
  be treated as a therapist, doctor, or emergency service. Safety replies are only training examples
  and offer no guarantee; in an emergency, contact local emergency services or a trusted
  adult/professional.
- **Data and style bias:** DailyDialog comes from social-media-style daily conversation; the corpus
  has era, cultural, and demographic biases. Although some filtering was done, it may still produce
  inappropriate output.
- **Not a general chatbot:** there is no large-scale pretraining or RLHF; complex tasks, code,
  long-form writing, and multilingual ability are out of scope.

## Data sources and licenses

- **Synthetic dialogue**: generated by `chatlm/synthetic.py`; no external model API is called.
- **DailyDialog**: Y. Li et al., *DailyDialog: A Manually Labelled Multi-turn
  Dialogue Dataset*, IJCNLP 2017. Paper: <https://arxiv.org/abs/1710.08979>;
  dataset card: <https://huggingface.co/datasets/li2017dailydialog/daily_dialog>.
  DailyDialog's license is **CC BY-NC-SA 4.0** (Attribution—NonCommercial—ShareAlike).
- **English first-name vocabulary** (used only for the memory-enhancement natural-name data): Moby
  Word List, Project Gutenberg eBook 3201, <https://www.gutenberg.org/ebooks/3201>.
- **Qwen2.5-0.5B-Instruct** (base model for Milltron-0.5B-V2): Alibaba Qwen, Apache-2.0;
  <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>.
- **Alpaca instruction data** (general instruction fine-tuning data for Milltron-0.5B-V2): Stanford
  Alpaca, CC BY-NC 4.0; <https://github.com/tatsu-lab/stanford_alpaca>. Like DailyDialog, this data
  permits non-commercial use only.
- Source code is provided under the MIT License in [LICENSE](LICENSE). DailyDialog data and
  checkpoints trained with it should be treated as for personal study, research, and non-commercial
  use only, and should follow the CC BY-NC-SA 4.0 attribution and share-alike requirements. For
  commercial use, retrain with data that does not carry those restrictions.

## Repository layout

```text
chatlm/
  config.py           model configuration and parameter count
  model.py            LLaMA-style Transformer + KV cache
  tokenizer.py        byte-level BPE tokenizer wrapper
  chat_format.py      chat template and SFT labels
  generation.py       top-k / top-p sampling, KV-cache generation
  synthetic.py        English synthetic dialogue generator
  build_data.py       DailyDialog cleaning, tokenizer training, data packing
  memory_tasks.py     in-context name/preference memory task generator
  build_memory_data.py memory-specific SFT data packing entry point
  finetune/           Qwen LoRA data, training, evaluation, and chat entry point for Milltron-0.5B-V2
  train.py            AdamW, cosine learning rate, validation and checkpoints
  checkpoint.py       single-file checkpoint (weights + config + tokenizer)
  chat.py             interactive terminal chat
  evaluate.py         validation loss + held-out conversation evaluation
configs/              model and per-stage training configurations
data/eval_cases.jsonl held-out evaluation conversations (keyword checks)
data/eval_memory.jsonl 47 memory stress tests
data/eval_cases_v2.jsonl 39 standard checks for Milltron-0.5B-V2
data/eval_coherence.jsonl 6 coherence checks related to the screenshot feedback
checkpoints/milltron-50m-v1-test.best.pt  final weights
reports/              final evaluation reports
windows_portable/     Windows x64 portable build scripts, launcher batch file, and docs
tests/                unit tests
start_chat.command    macOS/Linux launcher (requires a pre-built .venv)
install_and_chat.command  macOS/Linux one-step .venv creation, dependency install, and launch
```

## Tests

```bash
python -m pytest -q
```

Tests cover: exact parameter count for the 50M configuration, output shapes, no future-token leakage,
KV cache matching the full forward pass numerically, dialogue label alignment and truncation,
tokenizer round trip, checkpoint round trip, generation parameters, memory task generation, etc.,
22 tests in total. Development environment: Python 3.15.2, PyTorch 2.16.0, tokenizers 0.22.2;
`requirements.txt` pins tokenizers to `<1.0` (1.0 removed the trainer API used here).
