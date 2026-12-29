"""Rebuild the premise pool from the current Mathlib held in the fast store (mathlib-db), embed it with the
trained retriever, and rebuild the keyword index. Run after `mathlib-db/tools/update.py` so the reasoner
follows Mathlib as it changes; no retraining is needed for new lemmas (their text is embedded).
Usage: python3 -I build_pool_from_db.py <mathlib-db/data> <old_data_dir> <retriever_run_dir> <out_dir>
"""
import sys, os, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lnnr.db import FastDB
from lnnr.data import load
from lnnr.retrieval import Retriever
from lnnr.sparse import Keyword
from lnnr.tok import premise_text

DBDIR, OLD, RUN, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
t0 = time.time(); torch.set_num_threads(int(os.environ.get("THREADS", 2)))
fdb = FastDB(DBDIR)
old_pool, _ = load(OLD)
graph = pd.read_csv(os.environ.get('GRAPH_METRICS', '/mnt/project-files/mathlib-db/hf/MathlibGraph/v2/declaration/metrics.csv'),
                    usecols=['name', 'pagerank', 'dag_layer'], low_memory=False).drop_duplicates('name').set_index('name')
black = set(json.load(open(os.path.join(OLD, 'blacklist.json'))))
rows = []
for r in fdb.records():
    n = r['name']
    if n in black or '._' in n or n.startswith(('Mathlib.Meta', 'Mathlib.Tactic', 'Lean.')):
        continue
    rows.append(dict(name=n, statement=r['statement'], file_module=r['module'], in_degree=r['n_uses'], out_degree=r['n_needs'], doc=r.get('docstring')))
pool = pd.DataFrame(rows).drop_duplicates('name').reset_index(drop=True)
pool['pagerank'] = pool.name.map(graph.pagerank).fillna(graph.pagerank.median())
lay = pool.name.map(graph.dag_layer)
# new declarations: put them one layer above the median of known ones (no exact layer without Lean)
pool['dag_layer'] = lay.fillna(lay.median() + 1).clip(lower=0).astype(int)
pool['pid'] = np.arange(len(pool))
pool['is_new_since_graph'] = lay.isna()
print('pool', len(pool), 'new since MathlibGraph snapshot', int(pool.is_new_since_graph.sum()), f'{time.time() - t0:.0f}s', flush=True)
pool.to_parquet(f'{OUT}/pool.parquet')
# embed with the trained retriever
R = Retriever(RUN, old_pool)
ptoks = [premise_text(n, s) for n, s in zip(pool.name, pool.statement)]
P = torch.from_numpy(R.vocab.encode_many(ptoks, R.L)).long()
FE = torch.from_numpy(np.stack([np.log1p(pool.in_degree.values), np.log1p(pool.out_degree.values),
                                np.log(pool.pagerank.values + 1e-9) / 10, pool.dag_layer.values / 84.0], 1).astype(np.float32))
with torch.no_grad():
    PE = torch.cat([R.model(P[i:i + 4096], torch.ones(len(P[i:i + 4096]), dtype=torch.long), FE[i:i + 4096]) for i in range(0, len(P), 4096)])
torch.save(PE.half(), f'{OUT}/pool_emb.pt')
Keyword(pool, f'{OUT}/keyword')
json.dump({'mathlib': fdb.meta().get('mathlib_commit') if isinstance(fdb.meta(), dict) else None, 'n_pool': len(pool),
           'n_new': int(pool.is_new_since_graph.sum()), 'built_s': time.time() - t0}, open(f'{OUT}/pool_meta.json', 'w'), indent=1)
print('done', f'{time.time() - t0:.0f}s')
