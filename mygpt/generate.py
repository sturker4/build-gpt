"""Text generation with sampling (Module 17). Module 09's greedy `generate` is in mygpt/model/gpt.py.

NOTHING in this file is needed until Module 17. Then YOU write its functions here,
including the ``def`` lines (and the decorator), below the marker at the bottom. The
signatures are FROZEN: Module 17's CLI calls them.

=========================================================================================
MODULE 17. `generate` here starts as a copy of your Module 09 greedy generate (contract:
end of mygpt/model/gpt.py's docstring, "TASK 6"). The rules below replace that
contract's "Module 09 scope" paragraph: this generate does not raise for the sampling
arguments. Everything else there (crop, last position, no_grad, eval/train mode, the
copy for max_new_tokens = 0) stays. The one in gpt.py stays greedy-only.
=========================================================================================

sample_next_token(logits: Tensor, temperature: float, top_k: int | None,
                  top_p: float | None, generator: torch.Generator | None) -> Tensor
    logits: (B, V) float scores for the next token, one row per sequence (the last
            position's logits). Not modified (build new tensors; no in-place ops on it).
    Returns a (B, 1) int64 tensor of token ids, one per row.            [Tasks 1-4]

    Errors (ValueError): temperature < 0; top_k < 1; top_p outside 0 < top_p <= 1.
    Rules the tests check, each row on its own (notebook §4-§7):
      - temperature == 0 (Task 2): the argmax per row (ties: lowest id); no random
        numbers are drawn at all (the generator is not touched).
      - otherwise the token is drawn from softmax(logits / temperature), restricted by
        the filters that are not None, in this order: top_k, then top_p. Kept tokens
        share all the probability; filtered tokens get probability exactly 0.
      - top_k (Task 3), with k = min(top_k, V): an entry is filtered when it is STRICTLY
        smaller than the row's k-th largest value (entries tied with the k-th largest
        are kept, as in nanoGPT).
      - top_p (Task 4), on the distribution left after temperature and top_k: a token
        is KEPT when the total probability of the tokens ranked above it is < top_p,
        filtered otherwise. This is the inclusive rule: the token that carries the
        running total past top_p is kept, so the top token always survives. (Hugging
        Face's TopPLogitsWarper gives the same kept set; nanoGPT has no top-p.)
      - The draw must match exactly (tests compare tokens for a seed; it is what lets a
        seed reproduce Hugging Face's text; notebook §4 "The same seed is not enough"):
        one torch.multinomial draw per row over ALL V columns in id order (filtered
        entries stay in place with probability 0; no columns removed or reordered),
        rows in batch order, from the generator passed in (None means torch's global
        RNG).
    Example: logits [[2.0, 1.0, 0.5, 0.0, -1.0]] with top_k=2 can only return 0 or 1,
    with probabilities 0.731 and 0.269; with temperature=0 it returns [[0]].

generate(...), Module 17 behavior (same signature as in Module 09)   [Tasks 5-6]
    valid_vocab_size (Task 5): None leaves the model's whole output vocabulary available.
    Otherwise only IDs 0 .. valid_vocab_size-1 may be generated, even when padded output
    columns have larger scores. This option does NOT switch greedy decoding to sampling.
    It must be a positive Python int (not bool); otherwise raise ValueError naming
    valid_vocab_size before changing model mode. At each generation step it must be <= V
    in that step's logits, or raise ValueError naming valid_vocab_size. With zero new
    tokens no forward runs, so only its type/positivity can be checked.
    Suppress IDs >= valid_vocab_size BEFORE either greedy selection or sampling filters.
    This lets a model with 50304 output columns generate with GPT-2's 50257-token
    tokenizer. Generic default behavior and unpadded reference comparisons stay unchanged.
    Greedy or sampling:
      - GREEDY (exactly the Module 09 decoder) when temperature == 0, or when every
        sampling argument has its default (temperature 1.0, top_k None, top_p None,
        generator None). So generate(model, idx, n) is unchanged.
      - SAMPLING otherwise: each step's tokens (all rows at once) are what ONE
        sample_next_token call returns for that step's last-position logits (context
        cropped as in the greedy path), with the same temperature, top_k, top_p and
        generator; the tests replay this step by step.
    stop_token (Task 6), if not None, applies in both modes:
      - only GENERATED tokens count (a stop token inside the prompt does nothing);
      - a row is finished from the step at which it emits stop_token (that token is
        kept); at every later step the row still gets a token computed for it (so the
        random numbers each row receives never depend on which rows have stopped), but
        that token is replaced by stop_token: finished rows are padded with stop_token;
      - as soon as every row is finished, stop. The result is then (B, T + n) with
        n <= max_new_tokens (n = the step at which the last row finished). If some row
        never emits stop_token, n = max_new_tokens.
    Example (Module 09's rule model, prompts [[3,1,4,1,5,9],[2,7,1,8,2,8]], block_size 4):
    greedy gives new tokens [[7, 2, 1, 4], [3, 5, 1, 3]]; with stop_token=2 the result's
    new tokens are [[7, 2, 2, 2], [3, 5, 1, 3]].
    num_samples is not an argument: to get N samples of one prompt, the CLI repeats the
    prompt as N rows of idx and passes one generator.
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.
