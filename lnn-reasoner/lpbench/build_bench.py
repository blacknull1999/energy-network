"""Build the LeanPremise-comparable benchmark and full ground truth.
GT_E = premises named explicitly in the proof (MathlibGraph is_explicit), GT_A = every theorem constant in the proof term
(explicit + direct edges), both restricted to our premise pool (theorems, minus internal/instances/top-100) .
Benchmark theorems = LeanHammer test (376) / valid (395) names from HF hanwenzhu/leandojo_data_hammer.
Candidates of a test theorem = premises accessible to it in the LeanPremise v4.28 corpus (transitive imports + earlier in
its file) that are also in our pool, minus the theorem itself.
"""
import sys, json, gzip, numpy as np, pandas as pd, pickle, time
sys.path.insert(0, '/home/user/lp/code')
from lpcorpus import load_corpus, premise_string
LNN = '/mnt/project-files/lnn-reasoner'; G = '/mnt/project-files/mathlib-db/hf/MathlibGraph'; OUT = '/home/user/lp/bench'
pool = pd.read_parquet(f'{LNN}/data/pool.parquet')
pid = dict(zip(pool.name, pool.pid))
t0 = time.time()
srcs, tgts, expl = [], [], []
for ch in pd.read_csv(f'{G}/mathlib_edges.csv.gz', chunksize=2_000_000, dtype={'source': str, 'target': str}):
    ch = ch[ch.source.isin(pid) & ch.target.isin(pid) & (ch.source != ch.target)]
    srcs.append(ch.source.map(pid).values); tgts.append(ch.target.map(pid).values); expl.append(ch.is_explicit.astype(str).values == 'True')
s = np.concatenate(srcs); t = np.concatenate(tgts); x = np.concatenate(expl)
print('edges in pool', len(s), 'explicit', x.sum(), time.time() - t0, flush=True)
df = pd.DataFrame({'s': s, 't': t, 'x': x}).drop_duplicates(['s', 't'])
gtA = df.groupby('s').t.apply(lambda v: np.array(sorted(set(v)), dtype=np.int64)).to_dict()
gtE = df[df.x].groupby('s').t.apply(lambda v: np.array(sorted(set(v)), dtype=np.int64)).to_dict()
print(flush=True); print('thms with A', len(gtA), 'mean', np.mean([len(v) for v in gtA.values()]), 'with E', len(gtE), 'mean', np.mean([len(v) for v in gtE.values()]))
pickle.dump({'A': gtA, 'E': gtE}, open(f'{OUT}/gt.pkl', 'wb'))

prem, allp, imports = load_corpus('/home/user/lp/lpm')
lp_idx = {d['name']: i for i, d in enumerate(prem)}
alld = {d['name']: d for d in allp}
# map our pool -> LP corpus row (or -1)
pool_lp = np.array([lp_idx.get(n, -1) for n in pool.name], dtype=np.int64)
print('pool in LP corpus', (pool_lp >= 0).sum(), 'of', len(pool))
mod_of = np.array([prem[i]['module'] if i >= 0 else '' for i in pool_lp], dtype=object)
lin = np.array([prem[i]['line'] if i >= 0 else 10**9 for i in pool_lp]); col = np.array([prem[i]['column'] if i >= 0 else 0 for i in pool_lp])
mods_u, mod_code = np.unique(mod_of.astype(str), return_inverse=True)
mcode = {m: i for i, m in enumerate(mods_u)}
bench = {}
for split, fn in [('test', 'test.json'), ('valid', 'val.json')]:
    names = [d['full_name'] for d in json.load(open(f'/home/user/lp/raw/{fn}'))]
    states = {d['full_name']: (d['traced_tactics'][0]['state_before'] if d['traced_tactics'] else None) for d in json.load(open(f'/home/user/lp/raw/{fn}'))}
    rows = []
    for n in names:
        if n not in pid or n not in alld:
            continue
        q = pid[n]; d = alld[n]; m = d['module']
        acc_mods = imports.get(m, set()) - {m}
        inmod = (mod_code == mcode.get(m, -1)) & ((lin < d['line']) | ((lin == d['line']) & (col < d['column'])))
        cand = np.where((pool_lp >= 0) & (np.isin(mod_code, [mcode[a] for a in acc_mods if a in mcode]) | inmod))[0]
        cand = cand[cand != q]
        cs = set(cand.tolist())
        A = [p for p in gtA.get(q, []) if p in cs]; E = [p for p in gtE.get(q, []) if p in cs]
        rows.append(dict(name=n, pid=q, module=m, lp_decl=d, state_before=states[n], cand=cand.astype(np.int32), A=A, E=E))
    bench[split] = rows
    print(split, len(names), 'usable', len(rows), 'with A', sum(len(r['A']) > 0 for r in rows), 'with E', sum(len(r['E']) > 0 for r in rows),
          'mean |A|', np.mean([len(r['A']) for r in rows if r['A']]), 'mean cand', np.mean([len(r['cand']) for r in rows]), flush=True)
pickle.dump(bench, open(f'{OUT}/bench.pkl', 'wb'))
np.save(f'{OUT}/pool_lp.npy', pool_lp)
