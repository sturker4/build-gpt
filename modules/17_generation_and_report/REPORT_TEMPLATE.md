# REPORT — GPT-2 124M from scratch

<!-- Copy this file to REPORT.md at the repository root and fill in every section after your
Module 15 run and Module 16 evaluation. Rule for every number: say which command produced
it and which file it was read from, so someone with your repository and checkpoint can
reproduce it. Delete these comments when done. -->

## 0. Completion criteria (DESIGN §12.5)

Fill this table last, from the sections below. "Evidence" is the file (and line or step) the
number is read from, e.g. `logs/<run_name>/train.jsonl` or `eval/hellaswag_final.json`.

| Criterion | Target | Achieved | Met? | Evidence (path) |
|---|---|---|---|---|
| Tokens trained from random init (recipe of DESIGN §12.3) | ≥ 8B (≥ 80% of the plan) | | | |
| Validation loss, FineWeb-Edu val shard (your `evaluate_loss`) | ≤ 3.40 | | | |
| HellaSwag `acc_norm`, full 10,042 examples (your `evaluate_hellaswag`) | ≥ 0.28 | | | |
| Coherent multi-sentence samples at temperature 0.8–1.0 | ≥ 5 prompts (§4.2) | | | |
| Written failure analysis | §5 complete | | | |
| Checkpoint, logs and this report backed up; report committed | all preserved | | | |

For each criterion not met: by how much, and the most likely reason (point to §7).

## 1. Setup

| Item | Value |
|---|---|
| Repository commit (`git rev-parse HEAD`) | |
| Model config (`configs/<file>.toml`): n_layer, n_head, n_embd, block_size, vocab_size, dropout | |
| Parameter count (`get_num_params(non_embedding=False)`) | |
| Data: source, tokenizer, train/val tokens, shard count | |
| Training: total batch tokens, B, T, grad accumulation, max_steps, warmup, max/min lr, weight decay, betas, grad clip | |
| Hardware: machine, GPUs | |
| Software: torch, CUDA, Python versions | |
| Wall-clock time and tokens/sec | |

Anything you changed relative to the planned config, and why.

## 2. Compute: planned vs actual

One row per session on the training machine (Modules 14–16). On a machine you own, the
$ columns are 0; time still counts.

| Session | Machine and GPUs | Planned runtime | Spend cap (if paid) | Actual runtime | Actual $ | Evidence (path) |
|---|---|---|---|---|---|---|
| M15 pilot | | | | | | |
| M14 DDP check | | | | | | |
| M15 data prep | | | | | | |
| M15 full run | | | | | | |
| M16 eval | | | | | | |
| Storage and backups | — | — | | — | | |
| **Total** | | | | | | |

Did any session run over its plan or need a manual stop? What happened?

## 3. Loss curves

<!-- Plot train and val loss against step from logs/<run_name>/train.jsonl (the provided
plotting script). Embed or link the image. Mark the warmup end and any resumes. -->

- Final train loss: ___ (step ___); final val loss: ___; perplexity `exp(val loss)`: ___
- The same val loss protocol on OpenAI's GPT-2 124M with your `evaluate_loss`: ___
- What the curves show (spikes, plateaus, the effect of the schedule):

## 4. HellaSwag

| Model | acc | acc_norm | n | Command |
|---|---|---|---|---|
| OpenAI GPT-2 124M (`from_pretrained_gpt2`) | | | 10,042 | |
| Your checkpoint (step ___) | | | 10,042 | |

<!-- Both rows come from YOUR evaluate_hellaswag (DESIGN §4.4), full validation set. If you
evaluated intermediate checkpoints, add acc_norm against step as a table or plot. -->

## 5. Samples

### 5.1 One prompt, several temperatures

Prompt, seed and `--max-new-tokens` fixed; one control varied at a time. Paste the CLI's
output lines verbatim.

| Model | `--temperature` | `--top-k` / `--top-p` | Samples (one line each) |
|---|---|---|---|
| GPT-2 124M | 0 | — | |
| GPT-2 124M | 0.7 | top-k 50 | |
| GPT-2 124M | 1.0 | top-k 50 | |
| GPT-2 124M | 1.5 | — | |
| yours | 0 | — | |
| yours | 0.7 | top-k 50 | |
| yours | 1.0 | top-k 50 | |
| yours | 1.5 | — | |

Commands:

```bash
uv run python -m mygpt.cli.generate --ckpt gpt2 --prompt "..." --temperature 0.7 --top-k 50 --seed 42 --num-samples 3 --max-new-tokens 60
uv run python -m mygpt.cli.generate --ckpt <path to your checkpoint> --prompt "..." --temperature 0.7 --top-k 50 --seed 42 --num-samples 3 --max-new-tokens 60
```

### 5.2 Five prompts at temperature 0.8–1.0 (completion criterion)

At least five prompts of different kinds (a story opening, a factual statement, a
question, a list, a dialogue line), your checkpoint, one temperature in 0.8–1.0, the same
seed for every prompt. Paste each line verbatim and judge it.

| # | Prompt | `--temperature`, `--top-k` / `--top-p`, `--seed`, `--max-new-tokens` | Your model's sample | Coherent over several sentences? (yes / partly / no, and where it breaks) |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |

## 6. Qualitative failure analysis

For each failure: a quoted line, the settings that produced it, and one or two sentences on
why it happens (Module 17 §11). Compare your model with OpenAI's at the same settings.

### 6.1 Repetition loops

### 6.2 Drift

### 6.3 Prompt sensitivity

### 6.4 Anything else you noticed

(wrong facts, formatting habits of the training data, `<|endoftext|>` followed by unrelated
text, ...)

## 7. Limitations

What these results do not show, stated plainly. At least:

- **Evaluation coverage.** Val loss on one shard and one benchmark (HellaSwag) at 124M scale;
  what that leaves untested.
- **Single run.** One seed, no error bars; how much the numbers might move with another seed.
- **Comparison caveats.** Differences from OpenAI's GPT-2 (data: FineWeb-Edu vs WebText;
  token count; context length; vocabulary size) that make the comparison imperfect.
- **Samples.** Few prompts judged by you; what a careful evaluation would add.
- **Known bugs or shortcuts.** Anything you skipped, resumed around, or did not verify
  (for example bf16, NCCL or `torch.compile` behavior checked only on the cloud).

## 8. Reproducibility commands

Every command needed to go from an empty machine to the numbers above, in order:

```bash
# environment
# data preparation (Modules 10 / 15)
# training (Module 15), including the config file
# evaluation: val loss and HellaSwag (Module 16)
# samples (Module 17)
```

Files produced and where they live (checkpoints, logs, backup locations):

## 9. What I would change next time

Three concrete changes, each with the evidence above that motivates it.
