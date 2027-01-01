"""Training data v2: every proof state in mathlib-tactics (Mathlib 58f6e1a, 18/12/2026) whose proof term uses a premise
from our pool, plus the v1 root statements. LeanHammer test/valid theorems (and unlocated ones' whole files) are left out."""
import glob, pickle, numpy as np, pandas as pd, pyarrow.parquet as pq, time, sys
from transformers import AutoTokenizer
t0 = time.time(); L = 128
pool = pd.read_parquet('/mnt/project-files/lnn-reasoner/data/pool.parquet'); pid = dict(zip(pool.name, pool.pid))
R = pickle.load(open('/home/user/lp/v2/bench_ranges.pkl', 'rb')); ranges, whole = R['ranges'], R['whole_modules']
def excluded(mod, line):
    if mod in whole:
        return True
    return any(a <= line < b for a, b in ranges.get(mod, ()))
seen = {}; nrows = nexcl = 0
for f in sorted(glob.glob('/home/user/mi/mathlib-tactics/part-*.parquet')):
    t = pq.read_table(f, columns=['module', 'startPos', 'goals']).to_pylist()
    for r in t:
        nrows += 1
        if excluded(r['module'], r['startPos']['line']):
            nexcl += 1; continue
        for g in r['goals']:
            if not g['assigned']:
                continue
            ps = {pid[c] for c in g['usedConstants'] if c in pid}
            if not ps:
                continue
            pp = g['pp']
            if pp in seen:
                seen[pp] |= ps
            else:
                seen[pp] = ps
print('rows', nrows, 'excluded', nexcl, 'unique states with pool premises', len(seen), f'{time.time() - t0:.0f}s', flush=True)
def goal_first(pp):
    i = pp.rfind('⊢')
    return (pp[i:] + '\n' + pp[:i]).strip() if i >= 0 else pp
texts = [goal_first(k) for k in seen]; pos = [np.array(sorted(v), dtype=np.int32) for v in seen.values()]
tok = AutoTokenizer.from_pretrained('/home/user/lp/models/minilm6')
Q = np.zeros((len(texts), L), dtype=np.int32)
for i in range(0, len(texts), 20000):
    ids = tok(texts[i:i + 20000], truncation=True, max_length=L)['input_ids']
    for j, x in enumerate(ids):
        Q[i + j, :len(x)] = x
lens = (Q != 0).sum(1)
np.save('/home/user/lp/v2/Q_states.npy', Q); pickle.dump(pos, open('/home/user/lp/v2/pos_states.pkl', 'wb'))
print('done', len(texts), 'mean premises', np.mean([len(p) for p in pos]), 'median tokens', np.median(lens), 'truncated', (lens == L).mean(), f'{time.time() - t0:.0f}s')
