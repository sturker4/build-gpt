# build-gpt

A GPT-2 (124M) built from scratch in PyTorch, together with the course material used to
build it: one notebook per topic, the tests that check each piece, and empty starter
files so you can build it yourself.

You can also find my implementation built using the first versions of the notebooks published, 
made by claude. All of the code is written by me (besides a couple lines where I was too lazy, 
and frustrated, and asked claude to put em' down lol), and the noteobooks are created so that 
you can do the same!

It goes from "what is a tensor?" to a model you pretrain on real data: a scalar autograd
engine, a bigram model, an MLP with hand-written backpropagation, a BPE tokenizer, causal
self-attention, the full GPT-2 model, a data pipeline, a training loop with checkpoints
and mixed precision, and multi-GPU training.

I will keep updating this repo first with fine tuning and some RL to make it a chatbot, 
and then add a bigger model with more additions from more recent papers (reasoning, 
mixture of experts, rotary positions, RMSNorm etc.)

The course follows Andrej Karpathy's
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) lectures and
[build-nanogpt](https://github.com/karpathy/build-nanogpt).

## Two branches

| Branch | What is in `mygpt/` | Use it to |
|---|---|---|
| `main` | The finished code | Read a complete implementation, or run it |
| `starter` | Empty files: docstrings that state what each function must do, and nothing else | Write it yourself |

The notebooks and tests are the same on both branches.

## Setup

Requirements: macOS or Linux, Python 3.13, and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sturker4/build-gpt.git
cd build-gpt
git checkout starter      # skip this line to stay on the finished code
uv sync
uv run pytest -q
```

On `starter`, most tests fail until you write the code. That is the starting point.

## How to work through a module

Each module is a notebook under `modules/`. Open it in JupyterLab or VS Code:

```bash
uv run jupyter lab modules/01_autograd_engine/01_autograd_engine.ipynb
```

1. Run the setup cell, then read and run the notebook top to bottom. Answer the
   **Predict** questions in their cells before you write code.
2. Write the code in the `.py` file the notebook names under `mygpt/`. The docstring at
   the top of each file says exactly what to write.
3. Run that task's tests from the notebook cell, or from a terminal:
   `uv run pytest modules/01_autograd_engine -q`.

## Modules

| # | Module |
|---|---|
| 00 | Setup, Python refresh, tensors and shapes |
| 01 | Scalar autograd engine |
| 02 | Bigram language model |
| 03 | MLP language model with manual backpropagation |
| 04 | Bridge to PyTorch autograd |
| 05 | BPE tokenizer from scratch |
| 06 | GPT-2-compatible tokenizer |
| 07 | Causal self-attention |
| 08 | GPT-2 layers |
| 09 | Full GPT-2 model |
| 10 | Data pipeline |
| 11 | Training loop |
| 12 | Checkpoints, mixed precision and compile |
| 12b | Reading a model: activations, gradients, updates |
| 14 | Multi-GPU training with DDP |
| 15 | The pretraining run |
| 16 | Evaluation |
| 17 | Generation and report |

Modules 05–06 depend only on 00 and can be done alongside 01–04.

On `main`, Modules 00–15 are implemented, with three tests in Modules 07 and 15 still
failing. Modules 16 and 17 are not written yet.

## Layout

- `mygpt/`: the model, tokenizer, data pipeline and trainer.
- `mygpt_support/`: provided helpers (downloads, small datasets, plotting, checks). It
  contains no assigned code.
- `modules/`: one folder per module, holding its notebook and tests.
- `configs/`: training settings for a tiny CPU run, a single-GPU pilot and the full run.
- `tools/`: a data inventory script and an evaluation entry point.

## Tests

`uv run pytest` runs the standard tests on CPU without downloading anything. Other groups
are opt-in:

```bash
uv run pytest -m slow       # longer local checks
uv run pytest -m network    # downloads assets or data
uv run pytest -m gpu        # needs a CUDA GPU
uv run pytest -m ddp        # two local processes
```

## Licence

MIT. See `LICENSE`.
