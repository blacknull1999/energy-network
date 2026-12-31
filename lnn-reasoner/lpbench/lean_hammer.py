"""Hammer-style proof check in Lean 4.28 + Mathlib v4.28 with the premises each selector suggests.
For each test theorem the goal is its own statement (type_of% @Name) with the theorem itself removed from simp.
Tactic: simp / simp_all with the top 16, then aesop with the top 32 as unsafe apply rules (LeanHammer's aesop mode
uses the same 16/32 split); no external ATP (Zipperposition/Duper are not available offline here).
Usage: lean_hammer.py <ranks.pkl: {method: {name: [pool ids]}}> <out.json> [workers]"""
import sys, os, re, json, pickle, subprocess, time, concurrent.futures as cf
import pandas as pd
RANKS, OUT = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ML = '/home/user/lean/m428'
pool = pd.read_parquet('/mnt/project-files/lnn-reasoner/data/pool.parquet'); names = pool.name.values
R = pickle.load(open(RANKS, 'rb'))
plain = re.compile(r"^[A-Za-z_\u0370-\u03ff\u1d00-\u1dbf\u2070-\u209f][\w.'!?₀-₉ᵢ-ᵪ\u0370-\u03ff]*$")


def q(n):
    return n if plain.match(n) and '.«' not in n else '.'.join(f'«{p}»' for p in n.split('.'))


def example(name, prem):
    p16 = ', '.join(q(names[p]) for p in prem[:16]); p32 = prem[:32]
    alts = ['(simp; done)']
    if prem:
        alts += [f'(simp [{p16}]; done)', f'(simp_all [{p16}]; done)']
        rules = ', '.join(f'unsafe 20% apply {q(names[p])}' for p in p32)
        alts += [f'(aesop (add {rules}))']
    else:
        alts += ['(simp_all; done)', '(aesop)']
    body = '\n'.join(f'  | {a}' for a in alts)
    return f'attribute [-simp] {q(name)} in\nset_option maxHeartbeats 200000 in\nexample : type_of% @{q(name)} := by\n  first\n{body}\n'


items = [(m, n, pr) for m, d in R.items() for n, pr in d.items()]
chunks = [items[i::W * 3] for i in range(W * 3)]
os.makedirs(f'{ML}/Bench', exist_ok=True)


def run(ci):
    ch = chunks[ci]; lines = ['import Mathlib', '']; spans = []
    for m, n, pr in ch:
        s = len(lines) + 1; ex = example(n, pr).split('\n'); lines += ex; spans.append((s, len(lines), m, n))
    fn = f'{ML}/Bench/H{ci}.lean'; open(fn, 'w').write('\n'.join(lines))
    t = time.time()
    p = subprocess.run(['lake', 'env', 'lean', '-DmaxErrors=1000000', fn], cwd=ML, capture_output=True, text=True, timeout=7200)
    err_lines = set()
    for ln in (p.stdout + p.stderr).splitlines():
        mm = re.match(rf'.*H{ci}\.lean:(\d+):\d+: error', ln)
        if mm:
            err_lines.add(int(mm.group(1)))
    out = []
    for s, e, m, n in spans:
        out.append((m, n, not any(s <= x < e for x in err_lines)))
    print('chunk', ci, len(ch), f'{time.time() - t:.0f}s', flush=True)
    return out, p.stdout[-3000:]


res = []
with cf.ThreadPoolExecutor(W) as ex:
    for out, log in ex.map(run, range(len(chunks))):
        res += out
summ = {}
for m in R:
    ok = [n for mm, n, o in res if mm == m and o]
    summ[m] = {'proved': len(ok), 'n': len(R[m]), 'pct': round(100 * len(ok) / max(1, len(R[m])), 1)}
json.dump({'summary': summ, 'per_theorem': res}, open(OUT, 'w'), indent=0)
print(json.dumps(summ, indent=1))
