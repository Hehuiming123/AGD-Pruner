#!/usr/bin/env python3
"""Build the same seeded episode-level train/validation split as OpenVLA-OFT."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache_dir', required=True); p.add_argument('--output', required=True); p.add_argument('--seed', type=int, default=20260515); p.add_argument('--val_fraction', type=float, default=.1); a=p.parse_args()
    cache=Path(a.cache_dir); index=json.loads((cache/'index.json').read_text()); keys=[]; sample_keys=[]
    for item in index['shards']:
        for r in torch.load(cache/'shards'/item['file'], map_location='cpu', weights_only=False)['records']:
            m=r['meta']; k=f"{m.get('suite','unknown')}:{int(m.get('episode_index',m['dataset_index']))}"; keys.append(k); sample_keys.append(k)
    unique=sorted(set(keys)); random.Random(a.seed).shuffle(unique); n=max(1,round(len(unique)*a.val_fraction)); val=set(unique[:n]); train=set(unique[n:])
    out={'seed':a.seed,'val_fraction':a.val_fraction,'val_episode_keys':sorted(val),'train_episode_keys':sorted(train),'num_episodes':len(unique),'num_train_samples':sum(k in train for k in sample_keys),'num_val_samples':sum(k in val for k in sample_keys)}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out),flush=True)
if __name__=='__main__': main()
