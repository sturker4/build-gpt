"""PROVIDED CLI wiring for YOUR Module16 evaluators; no scoring algorithm here.

Run as `uv run python tools/evaluate_checkpoint.py --help`. A path loads your own
training checkpoint; `--ckpt gpt2` explicitly uses the upstream correctness reference.
The paired comparison must use the same data, B, T, batch count and precision.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from mygpt_support.testing import learner_attr


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--B', type=int, default=4)
    p.add_argument('--T', type=int, default=1024)
    p.add_argument('--num-batches', type=int, default=20)
    p.add_argument('--device', default='cpu')
    p.add_argument('--dtype', choices=['float32','bfloat16'],default='float32')
    p.add_argument('--hellaswag', action='store_true', help='explicitly run completion evaluation')
    p.add_argument('--hellaswag-limit', type=int, default=None)
    p.add_argument('--output', default=None)
    a = p.parse_args(argv)
    GPT=learner_attr('mygpt.model.gpt','GPT','M09')
    if a.ckpt=='gpt2':
        model=GPT.from_pretrained_gpt2()
    else:
        GPTConfig=learner_attr('mygpt.model.gpt','GPTConfig','M09')
        saved=torch.load(a.ckpt,map_location='cpu',weights_only=False)
        model=GPT(GPTConfig(**saved['config']['model']))
        model.load_state_dict(saved['model'])
    if a.T > model.config.block_size:
        raise ValueError('T exceeds checkpoint block_size')
    model=model.to(a.device)
    Loader=learner_attr('mygpt.data.loader','DataLoaderLite','M10')
    evaluate_loss=learner_attr('mygpt.eval.loss','evaluate_loss','M16')
    perplexity=learner_attr('mygpt.eval.loss','perplexity','M16')
    loss=evaluate_loss(model,Loader(a.data_dir,'val',a.B,a.T),a.num_batches,a.device,
                       None if a.dtype=='float32' else torch.bfloat16)
    result={'checkpoint':a.ckpt,'data_dir':a.data_dir,'B':a.B,'T':a.T,
            'num_batches':a.num_batches,'dtype':a.dtype,'loss':loss,'perplexity':perplexity(loss)}
    if a.hellaswag:
        Tokenizer=learner_attr('mygpt.tokenizer.gpt2','GPT2Tokenizer','M06')
        evaluate=learner_attr('mygpt.eval.hellaswag','evaluate_hellaswag','M16')
        if model.config.vocab_size < 50257:
            raise ValueError('HellaSwag GPT-2 tokenizer requires a GPT-2-sized vocabulary')
        result['hellaswag']=evaluate(model,Tokenizer.from_pretrained(),a.device,limit=a.hellaswag_limit)
        result['hellaswag_dtype']='float32'  # scoring uses M16's unchanged fp32 protocol
    text=json.dumps(result,indent=2)
    if a.output: Path(a.output).write_text(text+'\n')
    print(text)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
