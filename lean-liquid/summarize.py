"""Aggregate results: model (evaluate.py output), symbolic baseline (shorten.py output), ProofOptimizer."""
import json, sys, statistics as st, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--model', nargs='*', default=[]); ap.add_argument('--symbolic', default='results/results_symbolic_minif2f.jsonl')
ap.add_argument('--test', default='data/test_po.jsonl'); ap.add_argument('--out', default='results/results_summary.json')
a = ap.parse_args()
sys.path.insert(0, '.')
from common import ntok, clean_proof
T = {t['id']: t for t in map(json.loads, open(a.test))}
sym = {r['id']: r for r in map(json.loads, open(a.symbolic))} if a.symbolic else {}
ids = sorted(sym)
summary = {}
def red(o, n): return 1 - n / o if o else 0
def block(name, lens):  # lens: list of (orig, final)
    return dict(n=len(lens), mean_orig=st.mean(o for o, _ in lens), mean_final=st.mean(f for _, f in lens),
                mean_per_proof_reduction=st.mean(red(o, f) for o, f in lens),
                shortened=sum(f < o for o, f in lens))
base = {i: sym[i]['clean_len'] for i in ids if sym[i].get('orig_ok')}
summary['proofs_checked'] = len(base)
summary['ProofOptimizer_7B (their demo outputs, iterative)'] = block('po', [(base[i], ntok(T[i]['po_proof'])) for i in base])
summary['symbolic Lean-only shortener'] = block('sym', [(base[i], sym[i]['short_len']) for i in base])
models = {}
for path in a.model:
    M = {r['id']: r for r in map(json.loads, open(path))}
    common = [i for i in base if i in M and M[i].get('orig_ok')]
    g = [M[i]['rounds'][0] if M[i]['rounds'] else {} for i in common]
    single = [(base[i], r['greedy_len'] if r.get('greedy_ok') else base[i]) for i, r in zip(common, g)]
    first = [(base[i], r['best_len'] if r.get('best_len') else base[i]) for i, r in zip(common, g)]
    final = [(base[i], M[i]['final_len']) for i in common]
    both = [(base[i], min(M[i]['final_len'], sym[i]['short_len'])) for i in common]
    summary[f'{path}: [same problems] symbolic only'] = block('s', [(base[i], sym[i]['short_len']) for i in common])
    summary[f'{path}: [same problems] ProofOptimizer 7B'] = block('p', [(base[i], ntok(T[i]['po_proof'])) for i in common])
    summary[f'{path}: greedy, 1 try'] = dict(block('g', single), success_rate=sum(1 for r in g if r.get('greedy_ok')) / len(g))
    summary[f'{path}: best of greedy+samples, round 1'] = block('f', first)
    summary[f'{path}: after all rounds'] = block('a', final)
    summary[f'{path}: best of model and symbolic'] = block('b', both)
json.dump(summary, open(a.out, 'w'), indent=1, ensure_ascii=False)
for k, v in summary.items():
    if isinstance(v, dict):
        print(f"{k:60s} n={v['n']:3d} len {v['mean_orig']:.0f}->{v['mean_final']:.0f}  per-proof -{100*v['mean_per_proof_reduction']:.1f}%  shortened {v['shortened']}" + (f"  success {100*v['success_rate']:.1f}%" if 'success_rate' in v else ''))
    else:
        print(k, v)
