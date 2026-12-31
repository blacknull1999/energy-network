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
E = np.lib.format.open_memmap(out, mode='w+', dtype=np.float16, shape=(len(pool_lp), 768))
CH = 4000
for i in range(0, len(u), CH):
    ids = u[i:i + CH]
    E[ids] = enc.encode([premise_string(prem[pool_lp[p]]) for p in ids], bs=16).astype(np.float16)
    E.flush(); print(i + len(ids), '/', len(u), flush=True)
    open('/home/user/lp/bench/lp420_progress', 'w').write(str(i + len(ids)))
