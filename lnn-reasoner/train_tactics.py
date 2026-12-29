"""Train the CfC tactic-sketch decoder: goal embedding + premise summary -> tactic sequence.
Usage: python3 -I train_tactics.py <data_dir> <retriever_run_dir> <out_dir> [minutes]
"""
import sys, os, time, json, collections
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lnnr.data import load
from lnnr.retrieval import Retriever
from lnnr.model import TacticDecoder

DATA, RUN, OUT = sys.argv[1:4]
MIN = float(sys.argv[4]) if len(sys.argv) > 4 else 15
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(int(os.environ.get('THREADS', 4)))
T = 12
CASE_TAGS = {'zero', 'succ', 'nil', 'cons', 'empty', 'add', 'inl', 'inr', 'mk', 'h', 'hyp'}
pool, thm = load(DATA)
split = np.load(f'{RUN}/split.npy', allow_pickle=True)
ex = np.load(f'{RUN}/excluded_pids.npy')
R = Retriever(RUN, pool)
seqs = [[t for t in s if t not in CASE_TAGS] for s in thm.tactics]
cnt = collections.Counter(t for i, s in enumerate(seqs) if split[i] in ('train', 'stage2') for t in s)
tacs = [t for t, n in cnt.most_common(80) if n >= 50 and t.isidentifier() or t in ('rw', 'simp')]
tid = {t: i for i, t in enumerate(tacs)}
json.dump(tacs, open(f'{OUT}/tactics.json', 'w'))
has = np.array([len(s) > 0 for s in seqs])
QE = {}
for sp in ['train', 'stage2', 'val', 'random', 'novel']:
    idx = np.where((split == sp) & has)[0]
    QE[sp] = (idx, R.encode_queries(list(thm.statement.values[idx])))
prem = [p[~np.isin(p, ex)] for p in thm.premises]


def premise_summary(i):
    p = prem[i]
    return R.PE[torch.as_tensor(p)].mean(0) if len(p) else torch.zeros(R.PE.shape[1])


def tensors(sp, rows):
    idx, qe = QE[sp]
    g = qe[rows]
    p = torch.stack([premise_summary(idx[r]) for r in rows])
    dec = TacticDecoder(len(tacs))
    y = torch.full((len(rows), T), dec.eos)
    for j, r in enumerate(rows):
        s = [tid[t] for t in seqs[idx[r]] if t in tid][:T - 1]
        y[j, :len(s)] = torch.tensor(s, dtype=torch.long)
    x = torch.cat([torch.full((len(rows), 1), dec.bos), y[:, :-1]], 1)
    return g, p, x, y


model = TacticDecoder(len(tacs))
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
pool_rows = {sp: np.arange(len(QE[sp][0])) for sp in QE}
t0 = time.time(); step = 0
while time.time() - t0 < MIN * 60:
    sp = 'train' if np.random.rand() < 0.85 else 'stage2'
    rows = np.random.choice(pool_rows[sp], 256, replace=False)
    g, p, x, y = tensors(sp, rows)
    logits = model(g, p, x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step(); step += 1
    if step % 100 == 0:
        print(f'step {step} loss {loss.item():.3f}', flush=True)
torch.save({'model': model.state_dict(), 'tactics': tacs}, f'{OUT}/tactic_decoder.pt')

# evaluation: first-tactic accuracy and tactic-set F1 vs a majority baseline
maj_first = cnt.most_common(1)[0][0]
maj_set = [t for t, _ in cnt.most_common(3)]
res = {}
for sp in ['val', 'random', 'novel']:
    rows = np.arange(len(QE[sp][0]))
    g, p, x, y = tensors(sp, rows)
    gen = model.generate(g, p, T)
    f1s, f1m, acc, accm = [], [], [], []
    for j in range(len(rows)):
        gold = [tacs[t] for t in y[j].tolist() if t < len(tacs)]
        if not gold:
            continue
        pred = []
        for t in gen[j].tolist():
            if t >= len(tacs):
                break
            pred.append(tacs[t])
        def f1(a, b):
            a, b = set(a), set(b)
            if not a or not b:
                return 0.0
            pr = len(a & b) / len(a); rc = len(a & b) / len(b)
            return 0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        f1s.append(f1(pred, gold)); f1m.append(f1(maj_set, gold))
        acc.append(float(bool(pred) and pred[0] == gold[0])); accm.append(float(gold[0] == maj_first))
    res[sp] = {'n': len(acc), 'first_tactic_acc': float(np.mean(acc)), 'first_tactic_acc_majority': float(np.mean(accm)),
               'tactic_set_F1': float(np.mean(f1s)), 'tactic_set_F1_majority_top3': float(np.mean(f1m))}
    print(sp, res[sp], flush=True)
json.dump(res, open(f'{OUT}/tactic_results.json', 'w'), indent=1)
