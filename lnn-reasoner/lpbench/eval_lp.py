"""Evaluate a LeanPremise model on the bench. Usage: eval_lp.py <model_dir> <premise_emb.npy (LP corpus order) or 'compute'> <out.json>"""
import sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/lp/code')
from encode import Enc
from benchlib import *
MD, EMB, OUT = sys.argv[1:4]
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
pool = pd.read_parquet('/mnt/project-files/lnn-reasoner/data/pool.parquet')
pool_lp = np.load('/home/user/lp/bench/pool_lp.npy')
E = np.load(EMB, mmap_mode='r')
enc = Enc(MD)
ok = pool_lp >= 0
P = np.zeros((len(pool), E.shape[1]), dtype=np.float32)
P[ok] = E[pool_lp[ok]]
P /= np.linalg.norm(P, axis=1, keepdims=True).clip(min=1e-9)
res = {}; ranks = {}
for split in ['valid', 'test']:
    rows = [r for r in b[split] if r['A']]
    for style in ['lp_state', 'src_state', 'traced_state']:
        if style == 'lp_state':
            qs = [lp_state(r['lp_decl']) for r in rows]
        elif style == 'src_state':
            qs = [src_state(pool.statement[r['pid']]) for r in rows]
        else:
            rows2 = [r for r in rows if r['state_before']]
            qs = [r['state_before'] for r in rows2]
        rr = rows if style != 'traced_state' else rows2
        Q = enc.encode(qs, bs=16)
        tops = [rank_in_cand(P @ q, r['cand']) for q, r in zip(Q, rr)]
        res[f'{split}/{style}'] = {'A': metrics(tops, [r['A'] for r in rr]), 'E': metrics(tops, [r['E'] for r in rr])}
        ranks[f'{split}/{style}'] = {r['name']: t for r, t in zip(rr, tops)}
        print(split, style, res[f'{split}/{style}']['A'], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
pickle.dump(ranks, open(OUT.replace('.json', '_ranks.pkl'), 'wb'))
