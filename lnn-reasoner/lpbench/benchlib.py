import numpy as np, re

OPEN = {'(': ')', '{': '}', '[': ']', '⦃': '⦄', '{{': '}}'}


def split_binders(s):
    """Split a Lean signature 'binders : type' into (list of binder strings, type) at top level."""
    s = s.strip(); out = []; i = 0; n = len(s)
    while i < n:
        while i < n and s[i] == ' ':
            i += 1
        if i < n and s[i] in '({[⦃':
            depth = 0; j = i
            while j < n:
                c = s[j]
                if c in '({[⦃':
                    depth += 1
                elif c in ')}]⦄':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            out.append(s[i:j + 1]); i = j + 1
        else:
            break
    rest = s[i:].strip()
    if rest.startswith(':'):
        rest = rest[1:].strip()
    return out, rest


def binder_to_hyp(b, k):
    inner = b[1:-1].strip()
    if b[0] == '[':
        if re.match(r'^[^\s:]+\s*:', inner) and not inner.startswith('('):
            nm, ty = inner.split(':', 1)
            return f'{nm.strip()} : {ty.strip()}'
        return f'inst✝{"" if k == 0 else ""} : {inner}'
    depth = 0
    for j, c in enumerate(inner):
        if c in '({[⦃':
            depth += 1
        elif c in ')}]⦄':
            depth -= 1
        elif c == ':' and depth == 0 and inner[j:j + 2] != ':=':
            return f'{inner[:j].strip()} : {inner[j + 1:].strip()}'
    return inner


def state_from(binders, typ):
    hyps = [binder_to_hyp(b, i) for i, b in enumerate(binders)]
    return '\n'.join(hyps + [f'⊢ {typ}'])


def lp_state(decl):
    return state_from(decl['args'], decl['type'])


def src_state(statement):
    b, t = split_binders(statement)
    return state_from(b, t)


def metrics(rank_lists, golds, ks=(1, 5, 10, 16, 32, 64)):
    rec = {k: [] for k in ks}; mrr = []; full = {k: [] for k in ks}
    for top, g in zip(rank_lists, golds):
        g = set(g)
        if not g:
            continue
        for k in ks:
            h = len(g & set(top[:k]))
            rec[k].append(h / len(g)); full[k].append(h == len(g))
        hit = [j for j, p in enumerate(top) if p in g]
        mrr.append(1 / (hit[0] + 1) if hit else 0)
    r = {f'R@{k}': round(100 * float(np.mean(v)), 2) for k, v in rec.items()}
    r |= {f'Full@{k}': round(100 * float(np.mean(v)), 2) for k, v in full.items() if k in (16, 32)}
    r |= {'MRR': round(float(np.mean(mrr)), 4), 'n': len(mrr)}
    return r


def rank_in_cand(scores_full, cand, k=256):
    """scores_full: scores over our pool (len pool). return top-k pool ids restricted to cand."""
    s = scores_full[cand]
    kk = min(k, len(cand))
    top = np.argpartition(-s, kk - 1)[:kk]
    top = top[np.argsort(-s[top])]
    return cand[top].tolist()
