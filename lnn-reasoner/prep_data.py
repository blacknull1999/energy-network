"""Build training data: theorem statements + explicit premise sets + tactic sequences.
Usage: python3 -I prep_data.py <MathlibGraph_dir> <statements.parquet> <out_dir>
"""
import sys, os, re, json, gzip
import numpy as np, pandas as pd

G, ST, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
st = pd.read_parquet(ST)
st['name'] = st['name'].str.replace(r'\.\{[^}]*\}$', '', regex=True)
st = st.drop_duplicates('name', keep='first')
met = pd.read_csv(f'{G}/v2/declaration/metrics.csv', low_memory=False)
met = met.drop_duplicates('name')
print('metrics', len(met))

# explicit edges
src, tgt = [], []
for ch in pd.read_csv(f'{G}/mathlib_edges.csv.gz', chunksize=2_000_000, dtype={'source': str, 'target': str}):
    ch = ch[ch.is_explicit.astype(str) == 'True']
    src.append(ch.source.values); tgt.append(ch.target.values)
src = np.concatenate(src); tgt = np.concatenate(tgt)
print('explicit edges', len(src))
e = pd.DataFrame({'s': src, 't': tgt})
e = e[e.s != e.t]

decl = met[['name', 'kind', 'module', 'file_module', 'namespace_depth2', 'in_degree', 'out_degree', 'pagerank', 'community_id', 'dag_layer', 'is_instance']].copy()
decl = decl.merge(st[['name', 'statement', 'doc', 'kind']].rename(columns={'kind': 'src_kind'}), on='name', how='left')
internal = decl.name.str.contains(r'\._|\.match_\d|\.proof_\d|_aux_|\.eq_\d+$|\.eq_def$|\.inj$|\.injEq$|\.sizeOf_spec$|\.mk\.inj', regex=True)
decl['internal'] = internal
# premise candidates: theorems with statement text, not internal, not instances
is_thm = (decl.kind == 'theorem') & ~decl.internal & (decl.is_instance.astype(str) != 'True')
# explicit in-degree for blacklist
ecount = e.t.value_counts()
decl['exp_in'] = decl.name.map(ecount).fillna(0).astype(int)
cand = decl[is_thm & decl.statement.notna()].copy()
meta = cand.name.str.match(r'^(Mathlib\.(Meta|Tactic)|Lean\.|Std\.Tactic)')
black = set(cand[meta].name) | set(cand.sort_values('exp_in', ascending=False).name.head(100))  # tactic glue + top-100 lemmas
cand['blacklisted'] = cand.name.isin(black)
pool = cand[~cand.blacklisted].reset_index(drop=True)
pool['pid'] = np.arange(len(pool))
pid = dict(zip(pool.name, pool.pid))
print('premise pool', len(pool), 'blacklist sample', list(black)[:15])

# targets for training: theorems with statement text and >=1 pool premise
e2 = e[e.t.isin(pid)]
grp = e2.groupby('s').t.apply(lambda x: sorted(set(pid[v] for v in x)))
thm = cand[cand.name.isin(grp.index)].copy()
thm['premises'] = thm.name.map(grp)
thm['n_prem'] = thm.premises.map(len)
# tactic sequences
tac = {}
with open(f'{G}/tactic_usage.ndjson') as f:
    for ln in f:
        d = json.loads(ln)
        if d.get('tactics'):
            tac[d['name']] = d['tactics'][:32]
thm['tactics'] = thm.name.map(lambda n: tac.get(n, []))
thm['pool_id'] = thm.name.map(lambda n: pid.get(n, -1))
print('train theorems', len(thm), 'mean premises', thm.n_prem.mean(), 'median', thm.n_prem.median(), 'with tactics', (thm.tactics.map(len) > 0).mean())

pool.drop(columns=['exp_in']).to_parquet(f'{OUT}/pool.parquet')
thm[['name', 'module', 'file_module', 'namespace_depth2', 'statement', 'doc', 'premises', 'n_prem', 'tactics', 'pool_id', 'dag_layer']].to_parquet(f'{OUT}/theorems.parquet')
# premise->premise explicit dependency (for structural features / flow)
pp = e2[e2.s.isin(pid)]
np.save(f'{OUT}/pp_edges.npy', np.stack([pp.s.map(pid).values, pp.t.map(pid).values]).astype(np.int32))
json.dump(sorted(black), open(f'{OUT}/blacklist.json', 'w'), ensure_ascii=False)
