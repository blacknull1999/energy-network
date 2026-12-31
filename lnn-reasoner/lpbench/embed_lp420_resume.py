import sys, pickle, numpy as np
sys.path.insert(0, '/home/user/lp/code')
from encode import Enc
from lpcorpus import load_corpus, premise_string
import torch
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
pool_lp = np.load('/home/user/lp/bench/pool_lp.npy')
u = np.unique(np.concatenate([r['cand'] for r in b['test'] if r['A']]))
prem, _, _ = load_corpus('/home/user/lp/lpm')
enc = Enc('/home/user/lp/models/lp420', threads=int(sys.argv[1]))
out = '/home/user/lp/bench/lp420_test_emb.npy'
import os
start = int(open('/home/user/lp/bench/lp420_progress').read()) if os.path.exists('/home/user/lp/bench/lp420_progress') and os.path.exists(out) else 0
E = np.lib.format.open_memmap(out, mode='r+' if start else 'w+', dtype=np.float16, shape=(len(pool_lp), 768))
CH = 4000
for i in range(start, len(u), CH):
    ids = u[i:i + CH]
    E[ids] = enc.encode([premise_string(prem[pool_lp[p]]) for p in ids], bs=16).astype(np.float16)
    E.flush(); print(i + len(ids), '/', len(u), flush=True)
    open('/home/user/lp/bench/lp420_progress', 'w').write(str(i + len(ids)))
