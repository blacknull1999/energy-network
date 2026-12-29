"""Grid-search Langevin step size / noise / steps on the validation split (no test data touched).
Usage: python3 -I tune_langevin.py <data_dir> <retriever_run> <energy_dir> <out_json>"""
import sys, os, json, itertools
import numpy as np, torch
sys.argv_saved = list(sys.argv)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lnnr.data import load
from lnnr.retrieval import Retriever
from lnnr.model import ChainEnergy
from lnnr.langevin import langevin_select
DATA, RUN, EN, OUT = sys.argv[1:5]
torch.set_num_threads(4)
pool, thm = load(DATA)
ex = np.load(f'{RUN}/excluded_pids.npy')
prem = [set(p[~np.isin(p, ex)].tolist()) for p in thm.premises]
C = torch.load(f'{EN}/cands.pt', weights_only=False)
layer = torch.tensor(pool.dag_layer.clip(lower=0).values, dtype=torch.float32)
PE = torch.load(f'{RUN}/pool_emb.pt').float()
d = C['val']
rows = np.array([r for r in range(len(d['idx'])) if prem[d['idx'][r]]])[:400]
zs = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
ci = d['ci'][rows]; sd = d['sd'][rows]; sk = d['sk'][rows]
lay = layer[ci]; o = lay.argsort(dim=1, stable=True)
ci, sd, sk, lay = ci.gather(1, o), sd.gather(1, o), sk.gather(1, o), lay.gather(1, o)
dt = torch.cat([torch.ones(len(rows), 1), (lay[:, 1:] - lay[:, :-1]).clamp(min=0) / 10 + 0.1], 1)
s = torch.stack([zs(sd), zs(sk)], -1); g = d['qe'][rows]; c = PE[ci]
gold = [prem[d['idx'][r]] for r in rows]
def score(rank):
    r5 = np.mean([len(set(rk[:5]) & gg) / len(gg) for rk, gg in zip(rank, gold)])
    mrr = np.mean([next((1 / (i + 1) for i, x in enumerate(rk) if x in gg), 0) for rk, gg in zip(rank, gold)])
    return float(r5), float(mrr)
res = {}
for kind in ['cfc', 'deepsets']:
    grid = itertools.product([0.5, 1.0, 2.0], [0.1, 0.3], [30], ['score', 'onepass']) if kind == 'cfc' else itertools.product([1.0], [0.1, 0.3], [30], ['score', 'onepass'])
    M = ChainEnergy(use_cfc=kind == 'cfc'); M.load_state_dict(torch.load(f'{EN}/energy_{kind}.pt')); M.eval()
    with torch.no_grad():
        _, r1, _, _ = M(g, c, s, dt, torch.sigmoid(s.mean(-1)))
    res[f'{kind}/one_pass'] = score([ci[j][r1[j].argsort(descending=True)].tolist() for j in range(len(rows))])
    for lr, noise, steps, init in grid:
        s_init = s if init == 'score' else torch.stack([zs(r1), zs(r1)], -1)
        # langevin initialises z from mean of s channels; for 'onepass' feed r1 as the prior but keep true s for the energy
        m, E, rb = langevin_select(M, g, c, s, dt, steps=steps, lr=lr, noise=noise, init_override=zs(r1) if init == 'onepass' else None)
        rank = [ci[j][(m[j] + 1e-3 * torch.sigmoid(rb[j])).argsort(descending=True)].tolist() for j in range(len(rows))]
        rank_r = [ci[j][rb[j].argsort(descending=True)].tolist() for j in range(len(rows))]
        res[f'{kind}/lr{lr}_n{noise}_s{steps}_{init}_keyM'] = score(rank)
        res[f'{kind}/lr{lr}_n{noise}_s{steps}_{init}_keyR'] = score(rank_r)
        print(kind, lr, noise, steps, init, 'm', res[f'{kind}/lr{lr}_n{noise}_s{steps}_{init}_keyM'], 'r', res[f'{kind}/lr{lr}_n{noise}_s{steps}_{init}_keyR'], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
best = max((k for k in res if k.startswith('cfc/')), key=lambda k: res[k][1])
print('BEST', best, res[best], 'one_pass', res['cfc/one_pass'], 'deepsets one_pass', res['deepsets/one_pass'])
