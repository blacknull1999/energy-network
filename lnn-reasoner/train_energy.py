"""Stage 2: train the CfC chain-energy model (and a DeepSets ablation) on retriever candidate lists,
then evaluate retriever-only vs one-pass energy scores vs Langevin energy minimisation.
Usage: python3 -I train_energy.py <data_dir> <retriever_run_dir> <out_dir> [minutes] [use_cfc 1/0]
"""
import sys, os, time, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lnnr.data import load
from lnnr.retrieval import Retriever
from lnnr.model import ChainEnergy
from lnnr.langevin import langevin_select
from lnnr.sparse import Keyword, keyword_scores, merge_lists, rrf

DATA, RUN, OUT = sys.argv[1:4]
MIN = float(sys.argv[4]) if len(sys.argv) > 4 else 30
USE_CFC = (sys.argv[5] != '0') if len(sys.argv) > 5 else True
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
K = 32
pool, thm = load(DATA)
split = np.load(f'{RUN}/split.npy', allow_pickle=True)
ex = np.load(f'{RUN}/excluded_pids.npy')
exs = set(ex.tolist())
R = Retriever(RUN, pool)
KW = Keyword(pool, f'{RUN}/keyword')
layer = torch.tensor(pool.dag_layer.clip(lower=0).values, dtype=torch.float32)

cache = f'{OUT}/cands.pt'
if os.path.exists(cache):
    C = torch.load(cache, weights_only=False)
else:
    C = {}
    for sp in ['stage2', 'val', 'random', 'novel']:
        idx = np.where(split == sp)[0]
        stm = list(thm.statement.values[idx])
        qe = R.encode_queries(stm)
        own = thm.pool_id.values[idx]
        ci, cs = R.topk(qe, 100, exclude=ex, self_ids=own)
        ex_k = np.concatenate([ex, own[own >= 0]]) if sp == 'stage2' else ex
        ki, _ = KW.topk(stm, 100, exclude=ex_k) if sp != 'stage2' else (None, None)
        if sp == 'stage2':  # exclude each theorem's own entry row by row
            ki = np.zeros((len(idx), 100), np.int64)
            for b0 in range(0, len(idx), 512):
                kk, _ = KW.topk(stm[b0:b0 + 512], 101, exclude=ex)
                for j in range(len(kk)):
                    row = [v for v in kk[j] if v != own[b0 + j]][:100]
                    ki[b0 + j] = row
        dense = ci.numpy(); merged = np.array([merge_lists(dense[j], ki[j], K) for j in range(len(idx))])
        fused = [rrf([dense[j].tolist(), ki[j].tolist()]) for j in range(len(idx))]
        mi = torch.as_tensor(merged)
        sd = (qe.unsqueeze(1) * R.PE[mi]).sum(-1)
        sk = torch.as_tensor(keyword_scores(KW, stm, merged))
        C[sp] = dict(idx=idx, qe=qe, ci=mi, sd=sd, sk=sk, dense=dense, kw=ki, rrf=fused)
        print('candidates', sp, len(idx), flush=True)
    torch.save(C, cache)
prem = [set(p[~np.isin(p, ex)].tolist()) for p in thm.premises]


def zs(x):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)


def batch(sp, rows):
    d = C[sp]
    ci = d['ci'][rows]; sd = d['sd'][rows]; sk = d['sk'][rows]
    # proof-flow order: by dag layer (foundations first)
    lay = layer[ci]
    order = lay.argsort(dim=1, stable=True)
    ci = ci.gather(1, order); sd = sd.gather(1, order); sk = sk.gather(1, order); lay = lay.gather(1, order)
    dt = torch.cat([torch.ones(len(rows), 1), (lay[:, 1:] - lay[:, :-1]).clamp(min=0) / 10 + 0.1], 1)
    s = torch.stack([zs(sd), zs(sk)], -1)
    y = torch.tensor([[float(int(c) in prem[d['idx'][r]]) for c in row] for r, row in zip(rows, ci)])
    return d['qe'][rows], R.PE[ci], s, dt, y, ci


model = ChainEnergy(use_cfc=USE_CFC)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
tr_rows = np.arange(len(C['stage2']['idx']))
hasPos = np.array([bool(prem[C['stage2']['idx'][r]] & set(C['stage2']['ci'][r].tolist())) for r in tr_rows])
tr_rows = tr_rows[hasPos]
print('stage2 rows with a positive in top', K, ':', len(tr_rows), flush=True)
Bsz = 128
t0 = time.time(); step = 0
MAX_STEPS = int(os.environ.get('MAX_STEPS', 10**9))
while time.time() - t0 < MIN * 60 and step < MAX_STEPS:
    rows = np.random.choice(tr_rows, Bsz, replace=False)
    g, c, s, dt, y, _ = batch('stage2', rows)
    # context selections: teacher, noisy teacher, retriever prior
    mode = np.random.randint(3)
    if mode == 0:
        m_ctx = y
    elif mode == 1:
        flip = (torch.rand_like(y) < 0.1).float(); m_ctx = (y + flip) % 2
    else:
        m_ctx = torch.sigmoid(s.mean(-1) + 0.5 * torch.randn_like(y))
    E_pos, r, jepa, nhat = model(g, c, s, dt, m_ctx if mode else y)
    bce = F.binary_cross_entropy_with_logits(r, y, pos_weight=torch.tensor(4.0))
    # energy contrast: true selection vs 4 corrupted selections
    Es = [model(g, c, s, dt, y)[0]]
    for _ in range(4):
        yn = y.clone()
        for b in range(Bsz):
            pos = torch.where(y[b] > 0)[0]; neg = torch.where(y[b] == 0)[0]
            if len(pos) and np.random.rand() < 0.7:
                yn[b, pos[np.random.randint(len(pos))]] = 0
            k = np.random.randint(1, 3)
            yn[b, neg[torch.randperm(len(neg))[:k]]] = 1
        Es.append(model(g, c, s, dt, yn)[0])
    Es = torch.stack(Es, 1)
    nce = F.cross_entropy(-Es, torch.zeros(Bsz, dtype=torch.long))
    nl = F.mse_loss(nhat, y.sum(1))
    loss = bce + nce + 0.01 * nl
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    step += 1
    if step % 50 == 0:
        print(f'step {step} bce {bce.item():.3f} nce {nce.item():.3f} nhat {nl.item():.2f} {time.time() - t0:.0f}s', flush=True)
torch.save(model.state_dict(), f'{OUT}/energy_{"cfc" if USE_CFC else "deepsets"}.pt')


def recall(rank_ids, gold_sets, ks=(1, 5, 10, 16, 32, 100)):
    out = {}
    for k in ks:
        out[f'R@{k}'] = float(np.mean([len(set(r[:k]) & g) / len(g) for r, g in zip(rank_ids, gold_sets)]))
    mrr = []
    for r, g in zip(rank_ids, gold_sets):
        h = [i for i, x in enumerate(r) if x in g]
        mrr.append(1 / (h[0] + 1) if h else 0)
    out['MRR'] = float(np.mean(mrr)); out['n'] = len(gold_sets)
    return out


model.eval()
res = {}
for sp in ['val', 'random', 'novel']:
    d = C[sp]
    rows = np.array([r for r in range(len(d['idx'])) if prem[d['idx'][r]]])[:int(os.environ.get('EVAL_N', 10**9))]
    gold = [prem[d['idx'][r]] for r in rows]
    dense_rank = [d['dense'][r].tolist() for r in rows]
    kw_rank = [d['kw'][r].tolist() for r in rows]
    rrf_rank = [d['rrf'][r] for r in rows]
    one, lang = [], []
    for b0 in range(0, len(rows), 256):
        rr = rows[b0:b0 + 256]
        g, c, s, dt, y, ci = batch(sp, rr)
        with torch.no_grad():
            _, r1, _, _ = model(g, c, s, dt, torch.sigmoid(s.mean(-1)))
        m, Eb, rb = langevin_select(model, g, c, s, dt)
        for j, row in enumerate(rr):
            have = set(ci[j].tolist()); tail = [v for v in d['rrf'][row] if v not in have]
            one.append(ci[j][r1[j].argsort(descending=True)].tolist() + tail)
            key = m[j] + 1e-3 * torch.sigmoid(rb[j])
            lang.append(ci[j][key.argsort(descending=True)].tolist() + tail)
    res[sp] = {'dense': recall(dense_rank, gold), 'keyword': recall(kw_rank, gold), 'rrf_hybrid': recall(rrf_rank, gold), 'energy_one_pass': recall(one, gold), 'energy_langevin': recall(lang, gold)}
    print(sp, json.dumps(res[sp]), flush=True)
json.dump(res, open(f'{OUT}/energy_results_{"cfc" if USE_CFC else "deepsets"}.json', 'w'), indent=1)
