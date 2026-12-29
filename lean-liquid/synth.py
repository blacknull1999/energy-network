"""Synthetic 'bloating' of concise proofs into the verbose style that LLM provers write.
The (bloated -> original) direction gives training pairs whose target is a proof that
Lean already accepted, so the target is valid by construction."""
import random, re

def conclusion(statement):
    """goal text after the last top-level ':' of a theorem statement."""
    depth, last = 0, -1
    for i, c in enumerate(statement):
        if c in '([{⟨': depth += 1
        elif c in ')]}⟩': depth -= 1
        elif c == ':' and depth == 0 and statement[i:i+2] != ':=':
            last = i
    if last < 0:
        return None
    g = statement[last + 1:].strip()
    return ' '.join(g.split()) if g else None

def hyps(statement):
    """(name, type) of explicit hypotheses like (h₀ : 0 < x)."""
    out = []
    for m in re.finditer(r'\(([^()]*?)\s:\s([^()]*(?:\([^()]*\)[^()]*)*)\)', statement):
        names, ty = m.group(1).split(), ' '.join(m.group(2).split())
        for n in names:
            out.append((n, ty))
    return out

def indent(p, k=2):
    return '\n'.join(' ' * k + l for l in p.split('\n'))

def lines_of(p):
    return p.split('\n')

FRESH = ['h_main', 'h₁₀', 'h_aux', 'h_key', 'h_final', 'h_result', 'h₂₀', 'h_goal', 'hmain', 'h_step']
JUNK_TAILS = ['<;> linarith', '<;> norm_num', '<;> simp_all', '<;> nlinarith', '<;> ring_nf',
              '<;> norm_num at *', '<;> (try omega)', '<;> (try { simp })', '<;> try linarith',
              '<;> aesop', '<;> positivity', '<;> field_simp', '<;> ring_nf at * <;> linarith',
              '<;> simp [*] at *', '<;> omega']
POS_TACS = ['positivity', 'norm_num', 'linarith', 'nlinarith', 'simp', 'assumption']

def b_wrap_main(st, p, rng):
    g = conclusion(st)
    if not g or len(g) > 400: return None
    n = rng.choice(FRESH)
    fin = rng.choice([f'exact {n}', f'apply {n}', f'simpa using {n}', f'exact {n}', f'linarith [{n}]'])
    return f'  have {n} : {g} := by\n' + indent(p) + '\n  ' + fin

def b_nest(st, p, rng, depth=None):
    g = conclusion(st)
    if not g or len(g) > 300: return None
    depth = depth or rng.randint(2, 3)
    body = p
    for d in range(depth):
        n = f'h{d + 2}'
        body = f'  have {n} : {g} := by\n' + indent(body) + f'\n  exact {n}'
    return body

def b_tails(st, p, rng):
    L = lines_of(p)
    idx = [i for i, l in enumerate(L) if l.strip() and not l.rstrip().endswith((':= by', 'by', '[', ','))]
    if not idx: return None
    for i in rng.sample(idx, k=min(len(idx), rng.randint(1, 3))):
        ind = len(L[i]) - len(L[i].lstrip())
        tails = rng.sample(JUNK_TAILS, k=rng.randint(1, 3))
        L[i] = L[i] + '\n' + '\n'.join(' ' * ind + t for t in tails)
    return '\n'.join(L)

def b_dead_haves(st, p, rng):
    hs = hyps(st)
    L = lines_of(p)
    ind = len(L[0]) - len(L[0].lstrip())
    new = []
    for _ in range(rng.randint(1, 3)):
        r = rng.random()
        k = rng.randint(0, 99)
        if hs and r < 0.4:
            n, ty = rng.choice(hs)
            if len(ty) > 120: continue
            new.append(f'have h{k}{"ₐ" if r < .2 else "\'"} : {ty} := {rng.choice([n, "by assumption", f"by exact {n}", "by linarith"])}')
        elif hs and r < 0.6:
            n, _ = rng.choice(hs)
            new.append(f'have h_copy{k} := {n}')
        else:
            v = re.findall(r'\(([a-z])\s', st) or re.findall(r'\b([a-z])\b', st) or ['x']
            x = rng.choice(v)
            fact = rng.choice([f'0 ≤ {x} ^ 2', f'0 ≤ ({x} - 1) ^ 2', f'(0:ℝ) < 2', f'0 ≤ ({x} + 1) ^ 2',
                               f'(2:ℝ) ≠ 0', f'0 < (1:ℝ)'])
            tac = 'positivity' if '≤' in fact or '<' in fact else 'norm_num'
            new.append(f'have h_aux{k} : {fact} := by {rng.choice([tac, "nlinarith [sq_nonneg " + x + "]", "norm_num"])}')
    if not new: return None
    pos = rng.randint(0, max(0, len(L) - 1)) if rng.random() < .4 else 0
    while pos > 0 and (len(L[pos]) - len(L[pos].lstrip())) != ind:
        pos -= 1
    return '\n'.join(L[:pos] + [' ' * ind + n for n in new] + L[pos:])

def b_hints(st, p, rng):
    vs = re.findall(r'\(([a-z](?:\s+[a-z])*)\s*:\s*ℝ\)', st)
    xs = sorted({v for g in vs for v in g.split()})
    if not xs: return None
    def extra():
        a, b = rng.choice(xs), rng.choice(xs)
        return rng.choice([f'sq_nonneg ({a} - {b})', f'sq_nonneg ({a} + {b})', f'sq_nonneg {a}',
                           f'mul_self_nonneg ({a} - {b})', f'sq_nonneg ({a} * {b} - 1)', f'sq_abs {a}'])
    changed = [False]
    def rep(m):
        changed[0] = True
        inner = m.group(1)
        more = [extra() for _ in range(rng.randint(1, 4))]
        return 'nlinarith [' + ', '.join([x for x in [inner] if x.strip()] + more) + ']'
    q = re.sub(r'nlinarith \[([^\]]*)\]', rep, p, count=1)
    if not changed[0]:
        q = re.sub(r'\b(linarith|nlinarith)\b(?! \[)', lambda m: 'nlinarith [' + ', '.join(extra() for _ in range(rng.randint(2, 5))) + ']', p, count=1)
        if q == p: return None
    return q

def b_try(st, p, rng):
    L = lines_of(p)
    idx = [i for i, l in enumerate(L) if re.match(r'\s*(norm_num|simp|linarith|nlinarith|ring_nf|omega|positivity|field_simp)\b', l) and not l.rstrip().endswith('by')]
    if not idx: return None
    i = rng.choice(idx)
    ind = len(L[i]) - len(L[i].lstrip())
    extra = rng.sample(['(try norm_num)', '(try { simp_all })', 'try ring_nf', '(try linarith)', 'try positivity'], k=rng.randint(1, 2))
    L[i:i] = [' ' * ind + e for e in extra]
    return '\n'.join(L)

BLOATS = [b_wrap_main, b_nest, b_tails, b_dead_haves, b_hints, b_try]
WEIGHTS = [3, 1, 3, 3, 1, 1]

def bloat(statement, proof, rng, n_ops=None):
    n_ops = n_ops or rng.choice([1, 1, 2, 2, 3, 4])
    p = proof
    used = 0
    for _ in range(n_ops * 3):
        f = rng.choices(BLOATS, WEIGHTS)[0]
        q = f(statement, p, rng)
        if q and q != p:
            p = q; used += 1
            if used >= n_ops: break
    return p if used else None
