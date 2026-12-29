"""Lean-verified test: can a simple tactic script close the goal using only the premises a method suggests?
For each held-out theorem the goal is its own type in Mathlib (`type_of% @Name`), and the theorem itself is
erased from simp, so only the suggested premises (plus simp's default set) can help.
Methods: none (no premises), tfidf, dense, energy (CfC one pass, the reasoner's ranking), gold (premises the real proof names).
Usage: python3 -I lean_check.py <mathlib_dir> <out.json> [n_per_split] [k]
"""
import sys, os, re, json, subprocess, time, concurrent.futures as cf
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lnnr.data import load
from suggest import Reasoner

ML, OUT = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 150
K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
torch.set_num_threads(2)
pool, thm = load(f'{HERE}/data')
split = np.load(f'{HERE}/runs/main/split.npy', allow_pickle=True)
ex = np.load(f'{HERE}/runs/main/excluded_pids.npy')
rs = Reasoner(pool_dir=f'{HERE}/data')
names = pool.name.values
ok_name = re.compile(r"^[A-Za-z_\u0370-\u03ff][\w.'₀-₉ᵢ-ᵪ!?]*$")
rng = np.random.default_rng(1)
items = []
for sp in ['random', 'novel']:
    idx = [i for i in np.where(split == sp)[0] if ok_name.match(thm.name.values[i])]
    for i in rng.choice(idx, min(N, len(idx)), replace=False):
        gold = [names[p] for p in thm.premises.values[i] if p not in set(ex.tolist()) or sp == 'random']
        out = rs.suggest(thm.statement.values[i], thm.name.values[i], k=K)
        items.append(dict(split=sp, name=thm.name.values[i],
                          methods={'none': [], 'tfidf': out['keyword_top'][:K], 'dense': out['dense_top'][:K],
                                   'energy': out['ranked_all'][:K], 'gold': [names[p] for p in thm.premises.values[i]][:K]}))
print('suggestions done', len(items), flush=True)


def script(name, prem):
    prem = [p for p in prem if ok_name.match(p) and p != name]
    sl = ', '.join([f'-{name}'] + prem)
    alts = [f'(simp [{sl}]; done)', f'(simp_all [{sl}]; done)']
    if prem:
        alts.append('(first ' + ' '.join(f'| exact {p}' for p in prem) + ')')
        alts.append('(first ' + ' '.join(f'| (apply {p}; all_goals simp_all [-{name}]; done)' for p in prem) + ')')
    return f'example : type_of% @{name} := by\n  intros\n  first\n' + '\n'.join(f'    | {a}' for a in alts)


lines, where = ['import Mathlib', 'set_option maxHeartbeats 100000', ''], []
for it in items:
    for m, prem in it['methods'].items():
        start = len(lines) + 1
        body = script(it['name'], prem).split('\n')
        lines += body + ['']
        where.append((start, start + len(body) - 1, it['name'], m))
# split into chunks for parallel runs
NCH = 4
chunks = [[] for _ in range(NCH)]
for j, w in enumerate(where):
    chunks[j % NCH].append(w)


def run(ci):
    path = f'/tmp/lean_check_{ci}.lean'
    out_lines = ['import Mathlib', 'set_option maxHeartbeats 100000', 'set_option maxErrors 1000000', 'set_option linter.unusedTactic false', '']
    spans = []
    for (a, b, n, m) in chunks[ci]:
        s = len(out_lines) + 1
        out_lines += lines[a - 1:b] + ['']
        spans.append((s, s + (b - a), n, m))
    open(path, 'w').write('\n'.join(out_lines))
    t = time.time()
    p = subprocess.run(['lake', 'env', 'lean', '-DmaxErrors=1000000', path], cwd=ML, capture_output=True, text=True, timeout=7200)
    errs = {}
    for ln in (p.stdout + p.stderr).split('\n'):
        mm = re.match(rf'{re.escape(path)}:(\d+):\d+: error: (.*)', ln)
        if mm:
            errs.setdefault(int(mm.group(1)), []).append(mm.group(2))
    res = []
    for (s, e, n, m) in spans:
        msgs = [x for l, v in errs.items() if s <= l <= e for x in v]
        unknown = any('nknown' in x and ('constant' in x or 'identifier' in x) and n.split('.')[-1] in x for x in msgs) or \
                  any(l == s for l in errs if any('nknown' in x for x in errs[l]))
        res.append(dict(name=n, method=m, proved=not msgs, missing_in_lean=unknown, err=msgs[:1]))
    print('chunk', ci, f'{time.time() - t:.0f}s', flush=True)
    return res


with cf.ThreadPoolExecutor(2) as pool_:
    allres = sum(pool_.map(run, range(NCH)), [])
by = {}
for r in allres:
    by.setdefault(r['name'], {})[r['method']] = r
summary = {}
for sp in ['random', 'novel']:
    nm = [it['name'] for it in items if it['split'] == sp]
    usable = [n for n in nm if not by[n]['none']['missing_in_lean'] and not by[n]['gold']['missing_in_lean']]
    summary[sp] = {'n_sampled': len(nm), 'n_checkable': len(usable)}
    for m in ['none', 'tfidf', 'dense', 'energy', 'gold']:
        summary[sp][m] = sum(by[n][m]['proved'] for n in usable)
    summary[sp]['energy_only_not_none'] = sum(by[n]['energy']['proved'] and not by[n]['none']['proved'] for n in usable)
print(json.dumps(summary, indent=1))
json.dump({'summary': summary, 'k': K, 'items': items, 'results': allres}, open(OUT, 'w'), ensure_ascii=False, indent=1)
