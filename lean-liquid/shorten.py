"""Symbolic, Lean-verified proof shortener (the 'teacher' that makes real training pairs and the
symbolic baseline). Greedy: try a candidate edit, keep it only if Lean accepts the whole theorem and
the proof gets shorter in Lean tokens. Edits: replace the whole proof by one tactic, delete a block,
replace a `have` body by one tactic, unwrap `have h_main ... exact h_main`, drop `<;>` tails, drop hints."""
import json, os, re, sys, time, argparse, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_proof, assemble, ntok
MENU = ['linarith', 'nlinarith', 'norm_num', 'simp', 'omega', 'positivity', 'decide', 'ring_nf',
        'simp_all', 'norm_num [*] at *', 'field_simp', 'aesop', 'rfl', 'tauto', 'exact?'][:-1]

def ind(l): return len(l) - len(l.lstrip(' '))

def blocks(lines):
    """list of (start, end) line ranges: a line + its deeper-indented children and `<;>` continuations."""
    out, i, n = [], 0, len(lines)
    while i < n:
        k = ind(lines[i]); j = i + 1
        while j < n and (ind(lines[j]) > k or (ind(lines[j]) == k and lines[j].lstrip().startswith('<;>'))):
            j += 1
        out.append((i, j)); i = j
    return out

def all_blocks(lines, lo=0, hi=None):
    """blocks at every depth (outer first)."""
    hi = len(lines) if hi is None else hi
    res = []
    for (s, e) in blocks(lines[lo:hi]):
        s += lo; e += lo
        res.append((s, e))
        if e - s > 1:
            res += all_blocks(lines, s + 1, e)
    return res

def dedent(lines, k):
    return [l[k:] if l[:k].strip() == '' else l.lstrip() for l in lines]

def candidates(proof):
    L = proof.split('\n')
    top = blocks(L)
    base = ind(L[0])
    # 1. whole proof -> a single tactic
    for t in MENU:
        yield 'whole:' + t, ' ' * base + t
    # 1b. last top-level block alone (often the closing nlinarith/linarith carries the proof)
    if len(top) > 1:
        s, e = top[-1]
        yield 'last_block', '\n'.join(L[s:e])
    # 2. unwrap `have n : G := by <body>` ... `exact n`
    if len(top) == 2:
        (s1, e1), (s2, e2) = top
        m = re.match(r'\s*have\s+(\S+)\s*:.*:=\s*by\s*$', L[s1])
        if m and e1 - s1 > 1 and re.match(rf'\s*(exact|apply|simpa using|linarith \[)\s*{re.escape(m.group(1))}\]?\s*$', L[s2]):
            body = dedent(L[s1 + 1:e1], ind(L[s1 + 1]) - base)
            yield 'unwrap_main', '\n'.join(body)
    # 3. per-block edits
    for (s, e) in all_blocks(L):
        head = L[s]
        if e - s >= 1 and len(L) > 1:
            yield f'del:{s}', '\n'.join(L[:s] + L[e:])
        mh = re.match(r'(\s*have\s+[^:]+:.*:=\s*by)\s*$', head)
        if mh and e - s > 2:
            for t in ['linarith', 'nlinarith', 'norm_num', 'simp', 'omega', 'positivity', 'field_simp', 'simp_all', 'ring_nf', 'aesop']:
                yield f'have_tac:{s}:{t}', '\n'.join(L[:s] + [mh.group(1) + ' ' + t] + L[e:])
        # `<;>` continuation lines of this block
        for j in range(s + 1, e):
            if L[j].lstrip().startswith('<;>') and ind(L[j]) == ind(head):
                yield f'tail:{j}', '\n'.join(L[:j] + L[j + 1:])
    # 4. nlinarith hint pruning: drop one hint at a time
    for i, l in enumerate(L):
        m = re.search(r'nlinarith \[(.*)\]\s*$', l)
        if not m:
            continue
        parts, depth, cur = [], 0, ''
        for c in m.group(1):
            if c in '([{' : depth += 1
            if c in ')]}' : depth -= 1
            if c == ',' and depth == 0: parts.append(cur.strip()); cur = ''
            else: cur += c
        if cur.strip(): parts.append(cur.strip())
        if 1 < len(parts) <= 16:
            for k in range(len(parts)):
                q = parts[:k] + parts[k + 1:]
                yield f'hint:{i}:{k}', '\n'.join(L[:i] + [l[:m.start()] + 'nlinarith [' + ', '.join(q) + ']'] + L[i + 1:])
            yield f'hint_all:{i}', '\n'.join(L[:i] + [l[:m.start()] + 'nlinarith'] + L[i + 1:])

_repls = {}
def get_repl(header):
    from repl import Repl
    if header not in _repls:
        if len(_repls) >= 2:
            k = next(iter(_repls)); _repls.pop(k).kill()
        _repls[header] = Repl(header)
    return _repls[header]

def shorten_one(row, max_checks=80, budget_s=240, cand_timeout=12):
    t0 = time.time()
    r = get_repl(row['header'])
    st = row['statement']
    cur = clean_proof(row['proof'])
    ok, msg = r.check(assemble(st, cur), timeout=120, heartbeats=1000000)
    res = dict(id=row['id'], source=row.get('source'), name=row['name'], header=row['header'], statement=st,
               orig_proof=row['proof'], clean_proof=cur, orig_ok=ok, orig_msg=msg,
               orig_len=ntok(row['proof']), clean_len=ntok(cur), steps=[], checks=1)
    if not ok:
        res.update(short_proof=None, short_len=None, secs=time.time() - t0)
        return res
    checks, changed = 1, True
    failed = set()
    while changed and checks < max_checks and time.time() - t0 < budget_s:
        changed = False
        n0 = ntok(cur)
        for tag, cand in candidates(cur):
            if checks >= max_checks or time.time() - t0 > budget_s:
                break
            if not cand.strip() or ntok(cand) >= n0 or cand in failed:
                continue
            checks += 1
            ok, _ = r.check(assemble(st, cand), timeout=cand_timeout, heartbeats=200000)
            if ok:
                res['steps'].append(tag); cur = cand; changed = True
                break
            failed.add(cand)
    res.update(short_proof=cur, short_len=ntok(cur), checks=checks, secs=time.time() - t0)
    return res

def worker(args):
    try:
        return shorten_one(*args)
    except Exception as e:
        return dict(id=args[0]['id'], error=repr(e)[:300])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max_checks', type=int, default=80)
    ap.add_argument('--budget', type=float, default=240)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out)}
    rows = [r for r in rows if r['id'] not in done]
    if a.limit: rows = rows[:a.limit]
    print('todo', len(rows), flush=True)
    with mp.Pool(a.workers, maxtasksperchild=200) as pool, open(a.out, 'a') as f:
        for i, res in enumerate(pool.imap_unordered(worker, [(r, a.max_checks, a.budget) for r in rows])):
            f.write(json.dumps(res, ensure_ascii=False) + '\n'); f.flush()
            if i % 20 == 0:
                print(i, res.get('id'), res.get('clean_len'), '->', res.get('short_len'), res.get('error', ''), flush=True)
