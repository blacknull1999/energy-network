"""Texts in LeanPremise's own format (fully qualified, notation off, from their v4.28 extraction), goal first so truncation keeps it."""
import sys, pickle, numpy as np, pandas as pd, json
sys.path.insert(0, '/home/user/lp/code')
from lpcorpus import load_corpus
from benchlib import binder_to_hyp
from transformers import AutoTokenizer
L = 128
pool = pd.read_parquet('/mnt/project-files/lnn-reasoner/data/pool.parquet')
gt = pickle.load(open('/home/user/lp/bench/gt.pkl', 'rb'))['A']
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
prem, allp, imports = load_corpus('/home/user/lp/lpm')
alld = {d['name']: d for d in allp}


def ptext(d):
    s = f"{d['kind']} {d['name']} : {d['type']} | {' '.join(d['args'])}"
    if d.get('doc'):
        s += ' | ' + d['doc'].strip()[:200]
    return s


def qtext(d):
    hyps = [binder_to_hyp(x, i) for i, x in enumerate(d['args'])]
    return '⊢ ' + d['type'] + '\n' + '\n'.join(hyps)


has = np.array([n in alld for n in pool.name])
ptexts = [ptext(alld[n]) if h else f"theorem {n} : {s}" for n, s, h in zip(pool.name, pool.statement, has)]
qtexts = [qtext(alld[n]) if h else f"⊢ {s}" for n, s, h in zip(pool.name, pool.statement, has)]
tok = AutoTokenizer.from_pretrained('/home/user/lp/models/minilm6')


def enc(texts):
    out = np.zeros((len(texts), L), dtype=np.int32)
    for i in range(0, len(texts), 5000):
        ids = tok(texts[i:i + 5000], truncation=True, max_length=L)['input_ids']
        for j, x in enumerate(ids):
            out[i + j, :len(x)] = x
    return out


P = enc(ptexts); Q = enc(qtexts)
bench_names = {r['name'] for s in b for r in b[s]} | {d['full_name'] for fn in ['test.json', 'val.json'] for d in json.load(open(f'/home/user/lp/raw/{fn}'))}
rng = np.random.default_rng(0)
qids = np.array([q for q in gt if pool.name[q] not in bench_names and has[q]])
rng.shuffle(qids)
split = {'rr': qids[:6000], 'ev': qids[6000:7000], 'train': qids[7000:]}
mods = pool.file_module.fillna('').values
_, mcode = np.unique(mods, return_inverse=True)
np.savez('/home/user/lp/bench/train_data.npz', P=P, Q=Q, mcode=mcode, has=has, **{f'split_{k}': v for k, v in split.items()})
pickle.dump({'ptexts': ptexts, 'qtexts': qtexts}, open('/home/user/lp/bench/texts.pkl', 'wb'))
print({k: len(v) for k, v in split.items()}, 'bench names excluded', len(bench_names), 'pct truncated P', (P[:, -1] != 0).mean(), 'Q', (Q[:, -1] != 0).mean())
