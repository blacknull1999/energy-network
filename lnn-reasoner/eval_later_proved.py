"""Honest test on statements that had NO proof in the training snapshot (Mathlib 534cf0b, Feb 2026, `proof_wanted`)
but were proved later (present as theorems in the current mathlib-db). The reasoner only sees the Feb pool;
gold = theorems/lemmas named in the later proof (resolved against the current store).
Usage: python3 -I eval_later_proved.py <mathlib-db/data> <out.json>
"""
import sys, os, re, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from suggest import Reasoner
from lnnr.db import FastDB

DB, OUT = sys.argv[1:3]
POOL = sys.argv[3] if len(sys.argv) > 3 else f'{HERE}/data'
ONLY_PROVED = len(sys.argv) > 4
TACTIC_WORDS = {'by_cases', 'simp', 'rfl', 'exact', 'intro', 'cases', 'induction', 'constructor', 'trivial', 'decide'}
fdb = FastDB(DB)
st = pd.read_parquet(f'{HERE}/statements.parquet')
pw = st[st.kind == 'proof_wanted']
rs = Reasoner(pool_dir=POOL)  # default: Feb pool only, no knowledge of the later proof
hints = {h['name']: h['hint_names'] for h in json.load(open(f'{HERE}/data/proof_wanted_hints.json'))}
feb = set(rs.pool.name)
IDENT = re.compile(r"[A-Za-z_][\w.'₀-₉]*")
res = []
for _, r in pw.iterrows():
    rec = fdb.db.get(r['name'])
    if ONLY_PROVED and not (rec and rec['kind'] in ('theorem', 'lemma')):
        continue
    out = rs.suggest(r.statement, r['name'], k=16)
    item = dict(name=r['name'], statement=r.statement, hints=hints.get(r['name'], []),
                suggested=[p['name'] for p in out['premises']], flow=out['flow'], tactic_sketch=out['tactic_sketch'],
                lean_skeleton=out['lean_skeleton'], energy=out['energy'], ranked_all=out['ranked_all'],
                dense_top=out['dense_top'], keyword_top=out['keyword_top'])
    if hints.get(r['name']):
        item['hint_rank'] = {h: (out['ranked_all'].index(h) + 1 if h in out['ranked_all'] else None) for h in hints[r['name']]}
    if rec and rec['kind'] in ('theorem', 'lemma'):
        proof = fdb.db.proof(r['name']) or ''
        body = proof.split(':=', 1)[1] if ':=' in proof else proof
        ns = r['name'].split('.')[:-1]
        gold = set()
        for t in set(IDENT.findall(body)):
            for pre in ['.'.join(ns[:i]) for i in range(len(ns), -1, -1)]:
                cand = f'{pre}.{t}' if pre else t
                g = fdb.db.get(cand)
                if g and g['kind'] in ('theorem', 'lemma') and cand != r['name'] and t not in TACTIC_WORDS:
                    gold.add(cand); break
        gold |= set(fdb.needs(r['name'], limit=50))
        # dot notation on a hypothesis (hf.isImmersion.contMDiff): resolve the last component against the statement's head types
        for t in set(IDENT.findall(body)):
            parts = t.split('.')
            if len(parts) >= 2 and parts[0][:1].islower():
                for typ in set(re.findall(r'\b([A-Z]\w+)\b', r.statement + ' ' + proof[:300])):
                    for pre in ['', 'Manifold.']:
                        g = fdb.db.get(f'{pre}{typ}.{parts[-1]}')
                        if g and g['kind'] in ('theorem', 'lemma') and f'{pre}{typ}.{parts[-1]}' != r['name']:
                            gold.add(f'{pre}{typ}.{parts[-1]}')
        gold -= TACTIC_WORDS
        item['later_proof'] = proof[:600]
        item['gold'] = sorted(gold)
        item['gold_in_feb_pool'] = sorted(g for g in gold if g in feb)  # 'feb' = names in the pool used for this run
        g = set(item['gold_in_feb_pool'])
        if g:
            def rec_at(lst, k):
                return len(set(lst[:k]) & g) / len(g)
            item['recall'] = {m: {k: rec_at(out[m] if m != 'energy' else out['ranked_all'], k) for k in (1, 5, 10, 16)}
                              for m in ('energy', 'dense_top', 'keyword_top')}
            item['gold_rank_energy'] = {x: (out['ranked_all'].index(x) + 1 if x in out['ranked_all'] else None) for x in g}
    res.append(item)
    print(item['name'], item.get('recall', {}).get('energy'), item.get('hint_rank'), flush=True)
json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
