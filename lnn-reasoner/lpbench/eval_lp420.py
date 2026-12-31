import sys, json, pickle, numpy as np
sys.path.insert(0, '/home/user/lp/code')
from encode import Enc
from benchlib import *
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
P = np.load('/home/user/lp/bench/lp420_test_emb.npy').astype(np.float32)
enc = Enc('/home/user/lp/models/lp420', threads=1)
rows = [r for r in b['test'] if r['A']]
Q = enc.encode([lp_state(r['lp_decl']) for r in rows], bs=16)
tops = [rank_in_cand(P @ q, r['cand']) for q, r in zip(Q, rows)]
res = {'test/lp_state': {'A': metrics(tops, [r['A'] for r in rows]), 'E': metrics(tops, [r['E'] for r in rows])}}
print(res); json.dump(res, open('/home/user/lp/bench/lp420.json', 'w'), indent=1)
pickle.dump({'test/lp_state': {r['name']: t for r, t in zip(rows, tops)}}, open('/home/user/lp/bench/lp420_ranks.pkl', 'wb'))
