"""PROVIDED read-only inventory: file hashes, counts, and complete DDP rounds.

This calls YOUR Module10 file validator; it never tokenizes or partitions documents.
Use on the remote machine for real data. A manifest records files; it cannot prove
that train and validation contain distinct documents, which preparation must enforce.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from mygpt_support.testing import learner_attr
from mygpt_support.datasets import FINEWEB_EDU_REPO, FINEWEB_EDU_CONFIG, FINEWEB_EDU_REVISION


def inventory(data_dir, B, T, world_size):
    load = learner_attr('mygpt.data.prepare', 'load_datafile', 'M10')
    if min(B, T, world_size) < 1:
        raise ValueError('B, T, world_size must be positive')
    root = Path(data_dir)
    files = {'train': sorted(root.glob('*_train_*.bin')), 'val': sorted(root.glob('*_val_*.bin'))}
    if not all(files.values()):
        raise ValueError('Both train and val shards must exist')
    is_fineweb = all(p.name.startswith('edufineweb_') for paths in files.values() for p in paths)
    out = {'source': FINEWEB_EDU_REPO if is_fineweb else 'record source separately',
           'config': FINEWEB_EDU_CONFIG if is_fineweb else None,
           'revision': FINEWEB_EDU_REVISION if is_fineweb else None,
           'B': B, 'T': T, 'world_size': world_size, 'files': [], 'token_counts': {}, 'usable_tokens': {}}
    global_window = B*T*world_size
    for split, paths in files.items():
        total, usable = 0, 0
        for path in paths:
            n = len(load(path))
            rounds = max(0, (n-1)//global_window)
            if not rounds:
                raise ValueError(f'{path.name} cannot supply a full {world_size}-rank round; needs {global_window+1} tokens')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            out['files'].append({'name':path.name, 'split':split, 'tokens':n, 'bytes':path.stat().st_size,
                                 'sha256':digest.hexdigest(), 'complete_rounds':rounds})
            total += n
            usable += rounds*global_window
        out['token_counts'][split] = total
        out['usable_tokens'][split] = usable
    # This identity catches an identical shard copied to both splits, not arbitrary overlap.
    train_hashes = {f['sha256'] for f in out['files'] if f['split']=='train'}
    if any(f['sha256'] in train_hashes for f in out['files'] if f['split']=='val'):
        raise ValueError('Identical file appears in train and val')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--B', type=int, required=True)
    parser.add_argument('--T', type=int, required=True)
    parser.add_argument('--world-size', type=int, default=1)
    parser.add_argument('--output', default=None, help='optional manifest path; otherwise stdout only')
    args = parser.parse_args(argv)
    text = json.dumps(inventory(args.data_dir,args.B,args.T,args.world_size),indent=2)
    if args.output:
        Path(args.output).write_text(text+'\n')
    print(text)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
