"""Stage 2: graph-aware reranker on top of the fine-tuned encoder (dense + TF-IDF candidates, dependency/co-use graph features).
Usage: rerank.py <enc_dir> <out_dir>"""
import sys, os, json, pickle, time, numpy as np, pandas as pd, scipy.sparse as sp, torch, torch.nn.functional as F
sys.path.insert(0, '/home/user/lp/code')
from benchlib import metrics
from transformers import AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
ENC, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get('TH', 4)))
D = np.load('/home/user/lp/bench/train_data.npz'); T = pickle.load(open('/home/user/lp/bench/texts.pkl', 'rb'))
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
gt = pickle.load(open('/home/user/lp/bench/gt.pkl', 'rb'))['A']
pool = pd.read_parquet('/mnt/project-files/lnn-reasoner/data/pool.parquet'); N = len(pool)
bench_ids = {r['pid'] for s in b for r in b[s]}
train_q = set(D['split_train'].tolist())

# ---- dense embeddings
m = AutoModel.from_pretrained(f'{ENC}/ckpt').eval()
@torch.inference_mode()
def embed(ids, bs=256):
    out = []
    order = np.argsort(-(ids != 0).sum(1)); inv = np.empty_like(order); inv[order] = np.arange(len(order))
    for i in range(0, len(ids), bs):
        x = torch.from_numpy(ids[order[i:i + bs]]).long(); x = x[:, :int((x != 0).sum(1).max())]
        a = (x != 0).long(); h = m(input_ids=x, attention_mask=a).last_hidden_state; af = a.unsqueeze(-1).float()
        out.append(F.normalize((h * af).sum(1) / af.sum(1).clamp(min=1), dim=-1).numpy())
    return np.concatenate(out)[inv]
t0 = time.time()
if os.path.exists(f'{OUT}/pool_emb.npy'):
    PE = np.load(f'{OUT}/pool_emb.npy')
else:
    PE = embed(D['P']); np.save(f'{OUT}/pool_emb.npy', PE.astype(np.float16))
PE = PE.astype(np.float32); print('pool emb', time.time() - t0, flush=True)
rr = D['split_rr'][:3000]
from lpcorpus import load_corpus
_prem, _allp, _imports = load_corpus('/home/user/lp/lpm'); _alld = {d['name']: d for d in _allp}
pool_lp = np.load('/home/user/lp/bench/pool_lp.npy')
_mod = np.array([_prem[i]['module'] if i >= 0 else '' for i in pool_lp], dtype=object)
_lin = np.array([_prem[i]['line'] if i >= 0 else 10**9 for i in pool_lp]); _col = np.array([_prem[i]['column'] if i >= 0 else 0 for i in pool_lp])
_mu, _mc = np.unique(_mod.astype(str), return_inverse=True); _mcode = {m: i for i, m in enumerate(_mu)}
def accessible(q):
    d = _alld[pool.name[q]]; m = d['module']
    inmod = (_mc == _mcode.get(m, -1)) & ((_lin < d['line']) | ((_lin == d['line']) & (_col < d['column'])))
    c = np.where((pool_lp >= 0) & (np.isin(_mc, [_mcode[a] for a in _imports.get(m, set()) - {m} if a in _mcode]) | inmod))[0]
    return c[c != q]
rr = np.array([q for q in rr if pool.name[q] in _alld])
rr_acc = [accessible(q) for q in rr]
rr_keep = [i for i, c in enumerate(rr_acc) if len(set(gt[rr[i]].tolist()) & set(c.tolist()))]
rr = rr[rr_keep]; rr_acc = [rr_acc[i] for i in rr_keep]
print('rr with accessible gt', len(rr), flush=True)
qsets = {'rr': list(rr), 'test': [r['pid'] for r in b['test'] if r['A']], 'valid': [r['pid'] for r in b['valid'] if r['A']]}
QE = {k: embed(D['Q'][np.array(v)]) for k, v in qsets.items()}
# ---- TF-IDF (word pieces of fully qualified names)
tf = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_']*|[^\sA-Za-z0-9_]", sublinear_tf=True, min_df=2, max_features=300000, dtype=np.float32)
TP = tf.fit_transform(T['ptexts']); TQ = {k: tf.transform([T['qtexts'][q] for q in v]) for k, v in qsets.items()}
# ---- graphs (hide bench theorems' own proofs)
rows, cols = [], []
for q, ps in gt.items():
    if q in bench_ids:
        continue
    for p in ps:
        rows.append(q); cols.append(p)
DEP = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, N)); DEPU = ((DEP + DEP.T) > 0).astype(np.float32).tocsr()
cooc_r, cooc_c = [], []
for q, ps in gt.items():
    if q in train_q and 1 < len(ps) <= 30:
        for i in ps:
            for j in ps:
                if i != j:
                    cooc_r.append(i); cooc_c.append(j)
CO = sp.csr_matrix((np.ones(len(cooc_r), np.float32), (cooc_r, cooc_c)), shape=(N, N)); CO.sum_duplicates()
CO.data = np.log1p(CO.data)
pop = np.log1p(np.asarray(DEP.sum(0)).ravel())
mods = pool.file_module.fillna('').values
K1, K2 = 100, 32


def cands_for(qe, tq, q, allowed):
    s = PE @ qe; t = (TP @ tq.T).toarray().ravel()
    if allowed is None:
        mask = np.ones(N, bool); mask[q] = False
    else:
        mask = np.zeros(N, bool); mask[allowed] = True
    s = np.where(mask, s, -9); t = np.where(mask, t, -9)
    d = np.argpartition(-s, K1)[:K1]; d = d[np.argsort(-s[d])]
    k = np.argpartition(-t, K2)[:K2]; k = k[np.argsort(-t[k])]
    c = list(dict.fromkeys(d.tolist() + k.tolist()))
    return np.array(c), s, t, d


def feats(q, c, s, t, d):
    sc = s[c]; tc = t[c]
    drank = {p: i for i, p in enumerate(d)}
    dr = np.array([drank.get(p, K1 + 10) for p in c], np.float32)
    trank = np.argsort(np.argsort(-tc)).astype(np.float32)
    w = np.exp((sc - sc.max()) * 20)  # softmax-like weights of the candidate list
    sub_co = CO[c][:, c].toarray(); sub_dep = DEPU[c][:, c].toarray()
    np.fill_diagonal(sub_co, 0); np.fill_diagonal(sub_dep, 0)
    co = sub_co @ w; dep = sub_dep @ w
    co_top = sub_co[:, :8].max(1) if len(c) else co
    qm = mods[q]
    same = np.array([mods[p] == qm for p in c], np.float32)
    pref = np.array([len(os.path.commonprefix([mods[p].split('.'), qm.split('.')])) for p in c], np.float32)
    return np.stack([sc, sc - sc.max(), dr, tc, trank, co, dep, co_top, pop[c], same, pref, np.full(len(c), len(gt.get(q, [])) and 0)], 1)


def build(split, rows_bench=None):
    X, y, grp, C = [], [], [], []
    for i, q in enumerate(qsets[split]):
        allowed = rr_acc[i] if split == 'rr' else rows_bench[i]['cand']
        c, s, t, d = cands_for(QE[split][i], TQ[split][i], q, allowed)
        g = (set(gt.get(q, []).tolist()) & set(allowed.tolist())) if split == 'rr' else set(rows_bench[i]['A'])
        X.append(feats(q, c, s, t, d)); y.append(np.array([p in g for p in c])); grp.append(np.full(len(c), i)); C.append(c)
    return X, y, C


rb = {k: [r for r in b[k] if r['A']] for k in ['test', 'valid']}
Xr, yr, Cr = build('rr'); print('rr built', time.time() - t0, flush=True)
save = {'rr': (Xr, yr, Cr)}
clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, early_stopping=False, random_state=0)
clf.fit(np.concatenate(Xr), np.concatenate(yr))
res = {}; ranks = {}
for split in ['valid', 'test']:
    X, y, C = build(split, rb[split]); save[split] = (X, y, C)
    golds = [r['A'] for r in rb[split]]
    dense_tops, rr_tops, tf_tops = [], [], []
    for x, c in zip(X, C):
        dense_tops.append(c[np.argsort(x[:, 2])].tolist())
        rr_tops.append(c[np.argsort(-clf.predict_proba(x)[:, 1])].tolist())
    # dense-only must use full ranking (beyond the candidate list) for R@64
    full_dense = []
    for i, r in enumerate(rb[split]):
        s = PE[r['cand']] @ QE[split][i]; o = np.argsort(-s)[:256]; full_dense.append(r['cand'][o].tolist())
    rrf_tops = []
    for x, c in zip(X, C):
        sc = 1 / (60 + x[:, 2]) + 1 / (60 + x[:, 4]); rrf_tops.append(c[np.argsort(-sc)].tolist())
    res.setdefault(split, {})['rrf'] = metrics(rrf_tops, golds)
    res[split] |= {'dense': metrics(full_dense, golds), 'rerank': metrics(rr_tops, golds),
                  'dense_E': metrics(full_dense, [r['E'] for r in rb[split]]), 'rerank_E': metrics(rr_tops, [r['E'] for r in rb[split]])}
    ranks[split] = {'rrf': {r['name']: t for r, t in zip(rb[split], rrf_tops)}, 'dense': {r['name']: t for r, t in zip(rb[split], full_dense)}, 'rerank': {r['name']: t for r, t in zip(rb[split], rr_tops)}}
    print(split, json.dumps(res[split]), flush=True)
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1); pickle.dump(save, open(f'{OUT}/feats.pkl', 'wb'))
pickle.dump(ranks, open(f'{OUT}/ranks.pkl', 'wb')); pickle.dump(clf, open(f'{OUT}/reranker.pkl', 'wb'))
