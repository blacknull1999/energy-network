"""Non-neural baselines on the same splits: TF-IDF over Lean tokens, and graph popularity.
Usage: python3 -I baselines.py <data_dir> <retriever_run_dir> <out_json>
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lnnr.data import load
from lnnr.sparse import Keyword

DATA, RUN, OUT = sys.argv[1:4]
pool, thm = load(DATA)
split = np.load(f'{RUN}/split.npy', allow_pickle=True)
ex = np.load(f'{RUN}/excluded_pids.npy'); exs = set(ex.tolist())
prem = [set(p[~np.isin(p, ex)].tolist()) for p in thm.premises]
kw = Keyword(pool, f'{RUN}/keyword')
ks = (1, 5, 10, 16, 32, 100)
pop = [p for p in np.argsort(-pool.in_degree.values) if p not in exs][:100]


def metrics(ranks, golds):
    out = {f'R@{k}': float(np.mean([len(set(r[:k]) & g) / len(g) for r, g in zip(ranks, golds)])) for k in ks}
    m = []
    for r, g in zip(ranks, golds):
        h = [i for i, x in enumerate(r) if x in g]; m.append(1 / (h[0] + 1) if h else 0)
    out['MRR'] = float(np.mean(m)); out['n'] = len(golds)
    return out


res = {}
for sp in ['val', 'random', 'novel']:
    idx = [i for i in np.where(split == sp)[0] if prem[i]]
    golds = [prem[i] for i in idx]
    top, _ = kw.topk(list(thm.statement.values[idx]), 100, exclude=ex)
    res[sp] = {'tfidf': metrics(top.tolist(), golds), 'popularity': metrics([pop] * len(idx), golds)}
    print(sp, json.dumps(res[sp]), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
