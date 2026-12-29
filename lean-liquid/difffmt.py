"""Edit format for the 'diff' model: instead of rewriting the whole proof, the model writes a few
line edits. Input lines are numbered ("3|  linarith"); output is a list of ops
    @@ a b          replace input lines a..b (1-based, inclusive; b = a-1 means insert before a)
    <new lines>     zero or more replacement lines
An empty output means 'no change'."""
import difflib, re

def number(proof):
    return '\n'.join(f'{i + 1}|{l}' for i, l in enumerate(proof.split('\n')))

def make_ops(src, tgt):
    L, M = src.split('\n'), tgt.split('\n')
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, L, M, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        out.append(f'@@ {i1 + 1} {i2}')
        out += M[j1:j2]
    return '\n'.join(out)

OP = re.compile(r'^@@ (\d+) (\d+)\s*$')

def apply_ops(src, ops):
    L = src.split('\n')
    edits, cur = [], None
    for line in ops.split('\n'):
        m = OP.match(line)
        if m:
            cur = [int(m.group(1)), int(m.group(2)), []]; edits.append(cur)
        elif cur is not None:
            cur[2].append(line)
        elif line.strip():
            return None
    if not edits:
        return src
    edits.sort(key=lambda e: e[0])
    prev_end = 0
    for a, b, _ in edits:
        if a < 1 or b < a - 1 or b > len(L) or a <= prev_end:
            return None
        prev_end = max(prev_end, b)
    for a, b, new in reversed(edits):
        L[a - 1:b] = new
    out = '\n'.join(l for l in L)
    return out if out.strip() else None
