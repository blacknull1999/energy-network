"""Train the dual-encoder premise retriever (stage 1).
Usage: python3 -I train_retriever.py <data_dir> <out_dir> [minutes]
"""
import sys, os, time, json, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lnnr.tok import Vocab, premise_text, query_text
from lnnr.data import load, make_splits, excluded_pool_ids
from lnnr.model import TextEncoder

DATA, OUT = sys.argv[1], sys.argv[2]
MINUTES = float(sys.argv[3]) if len(sys.argv) > 3 else 60
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
L = 64

pool, thm = load(DATA)
split, held = make_splits(thm)
ex = excluded_pool_ids(thm, split, pool, held)
exs = set(ex.tolist())
ptoks = [premise_text(n, s) for n, s in zip(pool.name, pool.statement)]
q_stmt = [query_text(s) for s in thm.statement]
q_name = [query_text(s, n) for s, n in zip(thm.statement, thm.name)]
if os.path.exists(f'{OUT}/vocab.json'):
    vocab = Vocab.load(f'{OUT}/vocab.json')
else:
    tr = np.where(split == 'train')[0]
    vocab = Vocab.build([ptoks[i] for i in range(len(ptoks)) if i not in exs] + [q_name[i] for i in tr])
    vocab.save(f'{OUT}/vocab.json')
print('vocab', len(vocab.itos), flush=True)
P = torch.from_numpy(vocab.encode_many(ptoks, L)).long()
QS = torch.from_numpy(vocab.encode_many(q_stmt, L)).long()
QN = torch.from_numpy(vocab.encode_many(q_name, L)).long()
feat = np.stack([np.log1p(pool.in_degree.values), np.log1p(pool.out_degree.values),
                 np.log(pool.pagerank.values + 1e-9) / 10, pool.dag_layer.clip(lower=0).values / 84.0], 1).astype(np.float32)
FE = torch.from_numpy(feat)
np.save(f'{OUT}/split.npy', split.astype(str)); json.dump(sorted(held), open(f'{OUT}/held_modules.json', 'w'))
np.save(f'{OUT}/excluded_pids.npy', ex)

model = TextEncoder(len(vocab.itos), d=256, layers=1, max_len=L, out=256, n_feat=4)
print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', flush=True)
log_tau = torch.nn.Parameter(torch.tensor(math.log(0.05)))
opt = torch.optim.AdamW(list(model.parameters()) + [log_tau], lr=1e-3, weight_decay=0.01)

train_idx = np.where(split == 'train')[0]
prem = [p[~np.isin(p, ex)] for p in thm.premises]
train_idx = np.array([i for i in train_idx if len(prem[i])])
B = 384


def enc_premises(ids):
    ids = torch.as_tensor(ids)
    return model(P[ids], torch.ones(len(ids), dtype=torch.long), FE[ids])


@torch.no_grad()
def encode_pool(bs=4096):
    model.eval()
    out = torch.cat([enc_premises(torch.arange(i, min(i + bs, len(P)))) for i in range(0, len(P), bs)])
    model.train()
    return out


@torch.no_grad()
def evaluate(which, PE, use_name=False, ks=(1, 5, 10, 16, 32, 100)):
    model.eval()
    idx = np.where(split == which)[0]
    Q = QN if use_name else QS
    qe = torch.cat([model(Q[idx[i:i + 1024]], torch.zeros(len(idx[i:i + 1024]), dtype=torch.long)) for i in range(0, len(idx), 1024)])
    sc = qe @ PE.T
    sc[:, torch.as_tensor(ex)] = -1e9
    top = sc.topk(max(ks), dim=1).indices.numpy()
    rec = {k: [] for k in ks}; mrr = []
    for r, i in enumerate(idx):
        gold = set(prem[i].tolist())
        if not gold:
            continue
        for k in ks:
            rec[k].append(len(gold & set(top[r, :k].tolist())) / len(gold))
        hit = [j for j, p in enumerate(top[r]) if p in gold]
        mrr.append(1 / (hit[0] + 1) if hit else 0)
    model.train()
    return {f'R@{k}': float(np.mean(v)) for k, v in rec.items()} | {'MRR': float(np.mean(mrr)), 'n': len(mrr)}


t0 = time.time(); step = 0; best = -1; hist = []
while time.time() - t0 < MINUTES * 60:
    np.random.shuffle(train_idx)
    for b0 in range(0, len(train_idx) - B, B):
        bi = train_idx[b0:b0 + B]
        pos = [np.random.choice(prem[i], min(2, len(prem[i])), replace=False) for i in bi]
        cand = np.unique(np.concatenate(pos + [np.random.randint(0, len(P), B)]))
        cand = cand[~np.isin(cand, ex)]
        cmap = {c: j for j, c in enumerate(cand)}
        mask = torch.zeros(len(bi), len(cand), dtype=torch.bool)
        for r, i in enumerate(bi):
            for p in prem[i]:
                j = cmap.get(p)
                if j is not None:
                    mask[r, j] = True
        use_name = torch.rand(len(bi)) < 0.5
        qids = torch.where(use_name[:, None], QN[bi], QS[bi])
        q = model(qids, torch.zeros(len(bi), dtype=torch.long))
        pe = enc_premises(cand)
        logits = q @ pe.T / log_tau.exp().clamp(min=0.01)
        lse_all = torch.logsumexp(logits, 1)
        lse_pos = torch.logsumexp(logits.masked_fill(~mask, -1e9), 1)
        loss = (lse_all - lse_pos).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        step += 1
        if step % 50 == 0:
            print(f'step {step} loss {loss.item():.3f} tau {log_tau.exp().item():.3f} {time.time() - t0:.0f}s', flush=True)
        if step % 400 == 0 or time.time() - t0 > MINUTES * 60:
            PE = encode_pool()
            v = evaluate('val', PE)
            hist.append({'step': step, 'time': time.time() - t0, **v}); print('VAL', v, flush=True)
            if v['R@16'] > best:
                best = v['R@16']; torch.save({'model': model.state_dict(), 'tau': log_tau.data, 'L': L}, f'{OUT}/retriever.pt')
            if time.time() - t0 > MINUTES * 60:
                break
    else:
        continue
    break

ck = torch.load(f'{OUT}/retriever.pt'); model.load_state_dict(ck['model'])
PE = encode_pool()
torch.save(PE.half(), f'{OUT}/pool_emb.pt')
res = {s: {'statement_only': evaluate(s, PE), 'with_name': evaluate(s, PE, True)} for s in ['val', 'random', 'novel']}
json.dump({'history': hist, 'final': res}, open(f'{OUT}/retriever_results.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
