r"""Module 17: the command-line sampler. ``python -m mygpt.cli.generate --ckpt gpt2 --prompt "..."``

YOU write everything in this file, including the ``def`` lines, below the marker at the
bottom. The flag names are FROZEN; Modules 15/16 and your REPORT.md use them.

-----------------------------------------------------------------------------------------
main(argv: list[str] | None = None) -> list[str]
    A command-line sampler. main(["--ckpt", ...]) uses the given list of words;
    main() (argv None) uses the real command line, sys.argv[1:]. How you split the work
    into helper functions, and in what order you load, seed and batch, is yours; the
    rules below are what the tests observe.

    Flags (exactly these names; the defaults are part of the contract):
      --ckpt PATH|gpt2      required. "gpt2" means OpenAI's weights through
                            GPT.from_pretrained_gpt2() (Module 09). Anything else is the
                            path of a Module 11/12 checkpoint (see "Checkpoint" below).
      --prompt STR          default "Hello, I'm a language model,"
      --max-new-tokens N    int, default 30
      --temperature F       float, default 1.0
      --top-k K             int, default None (no top-k)
      --top-p P             float, default None (no top-p)
      --seed S              int, default 42
      --num-samples N       int, default 1
    You may add more optional flags (for example --device, default "cpu"). --help
    lists every flag and exits with status 0.

    Checkpoint: a file written with torch.save holding a dict. Its "model"
    entry is the model's state_dict; its "config" entry is asdict(TrainConfig), a plain
    dict whose "model" entry is a dict of GPTConfig fields. The CLI must sample from a
    GPT with exactly that architecture and those weights; other keys (optimizer, step,
    ...) are ignored. The file holds plain Python objects besides tensors, so loading
    it needs torch.load(..., weights_only=False); only load files you made.

    Sampling: the N = --num-samples lines are exactly what ONE call of Module 17's
    generate returns for the prompt's token ids (your Module 06 tokenizer) repeated as
    N rows, with the four sampling flags passed through, one torch.Generator seeded
    with --seed, and stop_token = 50256 ("<|endoftext|>").
    So the same --seed gives the same lines, the N lines of one run differ, and the CLI
    samples unless --temperature 0 (then every line is the greedy text).

    A training checkpoint may pad its model vocabulary (50304 output columns) beyond
    the tokenizer's meaningful IDs (tok.n_vocab = 50257). If model.config.vocab_size is
    larger than tok.n_vocab, pass valid_vocab_size=tok.n_vocab to generate, so neither
    greedy nor sampled output can contain an undecodable padding ID. When sizes match,
    omit that optional keyword; OpenAI's reference generation remains unchanged.

    Output: for each row in order, the text is the prompt followed by the generated
    tokens up to, not including, the first 50256 (all of them if there is none).
    Print each sample to stdout as EXACTLY ONE line, with every newline character in
    the text written as the two characters backslash and n. Print nothing else to
    stdout (progress or seed messages go to sys.stderr). Return the list of the N
    texts, with their real newlines.

    Example: main(["--ckpt", "gpt2", "--top-k", "50", "--seed", "42", "--num-samples", "4",
    "--max-new-tokens", "24"]) prints four lines, the first one
    Hello, I'm a language model, I create the model and it is not what I want as a programming language. It is what I use to write code

The file must also run as a program: python -m mygpt.cli.generate --help works (Module 10
§11, the __main__ guard).
-----------------------------------------------------------------------------------------
"""

import argparse
import sys

import torch

from mygpt import generate as generation

# Import the model/tokenizer modules inside main when needed, after parsing arguments:
# from mygpt.model import gpt
# from mygpt.tokenizer import gpt2
# This keeps this unfinished CLI importable while its prerequisite classes are unwritten.

# Write your code below this line.
