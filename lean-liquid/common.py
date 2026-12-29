"""Shared helpers: split a Lean file into header / statement / proof, strip comments,
count Lean tokens (ProofOptimizer/LeanPolish-style counter: comments ignored)."""
import re
from lean_counter import count_lean_tokens

DECL_RE = re.compile(r'^(theorem|lemma)\s+([^\s(:{\[]+)', re.M)

def strip_comments(s: str) -> str:
    out, i, L = [], 0, len(s)
    while i < L:
        if s.startswith('--', i):
            while i < L and s[i] != '\n':
                i += 1
            continue
        if s.startswith('/-', i):
            i += 2; d = 1
            while i < L and d > 0:
                if s.startswith('/-', i): d += 1; i += 2
                elif s.startswith('-/', i): d -= 1; i += 2
                else: i += 1
            continue
        out.append(s[i]); i += 1
    return ''.join(out)

def clean_proof(p: str) -> str:
    """remove comments, trailing spaces and blank lines; keep indentation."""
    p = strip_comments(p)
    lines = [l.rstrip() for l in p.split('\n')]
    lines = [l for l in lines if l.strip()]
    if not lines:
        return ''
    # dedent so the minimum indentation is 2
    ind = min(len(l) - len(l.lstrip(' ')) for l in lines)
    return '\n'.join('  ' + l[ind:] for l in lines)

def split_file(text: str):
    """returns dict(header, name, statement, proof) for the LAST theorem/lemma in file,
    where the theorem is `statement := by\n<proof>`; None if not parseable."""
    ms = list(DECL_RE.finditer(text))
    if not ms:
        return None
    m = ms[-1]
    pre = text[:m.start()]
    rest = text[m.start():]
    k = rest.find(':= by')
    if k < 0:
        return None
    statement = rest[:k].rstrip()
    proof = rest[k + len(':= by'):]
    if '\n' not in proof.strip('\n') and not proof.strip():
        return None
    header = strip_comments(pre).strip()
    # earlier helper decls in the same file stay in the header
    return dict(header=header, name=m.group(2), statement=statement,
                proof=proof.strip('\n'))

def assemble(statement: str, proof: str) -> str:
    return statement + ' := by\n' + proof + '\n'

def ntok(s: str) -> int:
    return count_lean_tokens(s)
