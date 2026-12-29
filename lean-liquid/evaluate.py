"""Evaluate on the ProofOptimizer demo problems: for each original proof, produce shortened proofs with
the liquid model (greedy + samples, optional extra rounds) and check every candidate with Lean."""
import json, os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_proof, assemble, ntok
from generate import Shortener
from repl import Repl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--test', default='data/test_po.jsonl')
    ap.add_argument('--out', required=True); ap.add_argument('--split', default='minif2f')
    ap.add_argument('--samples', type=int, default=8); ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    S = Shortener(a.ckpt, threads=a.threads)
    rows = [json.loads(l) for l in open(a.test)]
    rows = [r for r in rows if a.split == 'all' or r.get('split', a.split) == a.split]
    if a.limit: rows = rows[:a.limit]
    rows = rows[a.shard::a.nshard]
    done = set()
    if os.path.exists(a.out): done = {json.loads(l)['id'] for l in open(a.out)}
    repls = {}
    f = open(a.out, 'a')
    for r in rows:
        if r['id'] in done: continue
        t0 = time.time()
        if r['header'] not in repls:
            for k in list(repls): repls.pop(k).kill()
            repls[r['header']] = Repl(r['header'])
        R = repls[r['header']]
        st = r['statement']; cur = clean_proof(r['proof'])
        ok0, msg0 = R.check(assemble(st, cur), timeout=180)
        res = dict(id=r['id'], name=r['name'], orig_len=ntok(r['proof']), clean_len=ntok(cur), orig_ok=ok0,
                   po_len=ntok(r['po_proof']) if r.get('po_proof') else None, rounds=[])
        if ok0:
            best = cur
            for rd in range(a.rounds):
                cands = S.generate(st, best, n=1, temperature=0)
                greedy = cands[0] if cands else None
                if a.samples:
                    cands += S.generate(st, best, n=a.samples, temperature=a.temp)
                seen, info = set(), []
                for c in sorted(set(cands), key=ntok):
                    if not c.strip() or ntok(c) >= ntok(best): continue
                    ok, msg = R.check(assemble(st, c), timeout=60)
                    info.append(dict(len=ntok(c), ok=ok, greedy=(c == greedy), msg=msg[:120]))
                    if ok:
                        new = c; break
                else:
                    new = None
                g_ok = None
                if greedy is not None and ntok(greedy) < ntok(best):
                    g = [i for i in info if i['greedy']]
                    if g: g_ok = g[0]['ok']
                    else:
                        g_ok, _ = R.check(assemble(st, greedy), timeout=60)
                res['rounds'].append(dict(n_cands=len(cands), greedy_len=ntok(greedy) if greedy else None,
                                          greedy_ok=g_ok, best_len=ntok(new) if new else None, tried=info[:12]))
                if new is None: break
                best = new
            res['final_proof'] = best; res['final_len'] = ntok(best)
        res['secs'] = time.time() - t0
        f.write(json.dumps(res, ensure_ascii=False) + '\n'); f.flush()
        print(r['id'], res['clean_len'], '->', res.get('final_len'), 'po', res['po_len'], f"{res['secs']:.0f}s", flush=True)

if __name__ == '__main__':
    main()
