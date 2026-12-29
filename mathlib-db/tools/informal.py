"""Chuyển tên và phát biểu Lean sang tiếng Anh thường (không cần LLM) để tìm bằng ngôn ngữ tự nhiên."""
import re

# tên viết tắt trong Mathlib -> từ thường
WORDS = {
    'nat': 'natural number', 'int': 'integer', 'rat': 'rational number', 'real': 'real number', 'complex': 'complex number',
    'nnreal': 'nonnegative real', 'ennreal': 'extended nonnegative real', 'ereal': 'extended real', 'zmod': 'integers modulo n',
    'finset': 'finite set', 'fintype': 'finite type', 'multiset': 'multiset', 'set': 'set', 'list': 'list', 'fin': 'finite index',
    'card': 'cardinality number of elements', 'ncard': 'cardinality', 'encard': 'cardinality', 'sqrt': 'square root',
    'sq': 'square', 'pow': 'power', 'zpow': 'integer power', 'npow': 'power', 'rpow': 'real power', 'cpow': 'complex power',
    'mul': 'multiplication product times', 'add': 'addition sum plus', 'sub': 'subtraction minus', 'div': 'division divide',
    'inv': 'inverse', 'neg': 'negation negative', 'abs': 'absolute value', 'norm': 'norm', 'nnnorm': 'norm', 'dist': 'distance',
    'le': 'less than or equal', 'lt': 'less than', 'ge': 'greater than or equal', 'gt': 'greater than', 'eq': 'equal',
    'ne': 'not equal', 'iff': 'if and only if', 'imp': 'implies', 'not': 'not', 'and': 'and', 'or': 'or',
    'pos': 'positive', 'nonneg': 'nonnegative', 'nonpos': 'nonpositive', 'zero': 'zero', 'one': 'one', 'two': 'two',
    'succ': 'successor', 'pred': 'predecessor', 'dvd': 'divides divisible', 'gcd': 'greatest common divisor',
    'lcm': 'least common multiple', 'prime': 'prime', 'coprime': 'coprime relatively prime', 'mod': 'modulo remainder',
    'emod': 'modulo remainder', 'factorial': 'factorial', 'choose': 'binomial coefficient choose', 'fib': 'fibonacci',
    'deriv': 'derivative', 'fderiv': 'derivative', 'hasderivat': 'has derivative', 'integral': 'integral',
    'intervalintegral': 'integral over interval', 'tendsto': 'tends to limit convergence', 'lim': 'limit',
    'cont': 'continuous', 'continuous': 'continuous', 'continuouson': 'continuous on', 'uniformcontinuous': 'uniformly continuous',
    'differentiable': 'differentiable', 'iscompact': 'compact', 'isopen': 'open set', 'isclosed': 'closed set',
    'connected': 'connected', 'isconnected': 'connected', 'metric': 'metric space', 'emetric': 'metric',
    'filter': 'filter', 'nhds': 'neighborhood', 'attop': 'at infinity', 'cauchy': 'cauchy', 'cauchyseq': 'cauchy sequence',
    'seq': 'sequence', 'summable': 'summable series converges', 'tsum': 'infinite sum series', 'hassum': 'has sum series',
    'exp': 'exponential', 'log': 'logarithm', 'sin': 'sine', 'cos': 'cosine', 'tan': 'tangent', 'arctan': 'arctangent',
    'pi': 'pi', 'polynomial': 'polynomial', 'degree': 'degree', 'natdegree': 'degree', 'eval': 'evaluate', 'roots': 'roots',
    'root': 'root', 'isroot': 'root', 'coeff': 'coefficient', 'monic': 'monic', 'irreducible': 'irreducible',
    'matrix': 'matrix', 'det': 'determinant', 'trace': 'trace', 'transpose': 'transpose', 'charpoly': 'characteristic polynomial',
    'eigenvalue': 'eigenvalue', 'rank': 'rank', 'finrank': 'dimension', 'module': 'module vector space', 'submodule': 'subspace submodule',
    'linearmap': 'linear map', 'linearequiv': 'linear isomorphism', 'ker': 'kernel', 'range': 'range image',
    'span': 'span', 'basis': 'basis', 'linearindependent': 'linearly independent', 'inner': 'inner product',
    'group': 'group', 'subgroup': 'subgroup', 'monoid': 'monoid', 'ring': 'ring', 'field': 'field', 'ideal': 'ideal',
    'quotient': 'quotient', 'hom': 'homomorphism', 'iso': 'isomorphism', 'equiv': 'equivalence bijection',
    'orderof': 'order of element', 'index': 'index', 'sylow': 'sylow', 'normal': 'normal', 'center': 'center',
    'comm': 'commutative', 'assoc': 'associative', 'distrib': 'distributive', 'cancel': 'cancel', 'injective': 'injective one to one',
    'surjective': 'surjective onto', 'bijective': 'bijective', 'inj': 'injective', 'mono': 'monotone', 'monotone': 'monotone increasing',
    'antitone': 'decreasing', 'strictmono': 'strictly increasing', 'max': 'maximum', 'min': 'minimum', 'sup': 'supremum',
    'inf': 'infimum', 'isup': 'supremum', 'iinf': 'infimum', 'sum': 'sum', 'prod': 'product', 'image': 'image',
    'preimage': 'preimage', 'subset': 'subset', 'mem': 'member element of', 'union': 'union', 'inter': 'intersection',
    'compl': 'complement', 'empty': 'empty', 'univ': 'universe whole', 'nonempty': 'nonempty', 'infinite': 'infinite',
    'finite': 'finite', 'countable': 'countable', 'measure': 'measure', 'measurable': 'measurable', 'ae': 'almost everywhere',
    'prob': 'probability', 'expectation': 'expectation', 'variance': 'variance', 'indep': 'independent',
    'graph': 'graph', 'simplegraph': 'graph', 'adj': 'adjacent', 'walk': 'walk path', 'cycle': 'cycle', 'tree': 'tree',
    'perm': 'permutation', 'sign': 'sign', 'convex': 'convex', 'concave': 'concave', 'convexon': 'convex function',
    'irrational': 'irrational', 'algebraic': 'algebraic', 'transcendental': 'transcendental', 'cardinal': 'cardinal',
    'ordinal': 'ordinal', 'zorn': 'zorn lemma', 'exists': 'exists', 'forall': 'for all', 'unique': 'unique',
    'self': 'itself', 'sq_nonneg': 'square nonnegative', 'triangle': 'triangle', 'angle': 'angle', 'inner_mul_le_norm_mul_norm': 'cauchy schwarz',
}
SYM = [('∑', ' sum '), ('∏', ' product '), ('∫', ' integral '), ('∣', ' divides '), ('≤', ' less than or equal '),
       ('≥', ' greater than or equal '), ('<', ' less than '), ('>', ' greater than '), ('≠', ' not equal '),
       ('=', ' equals '), ('∈', ' in '), ('∉', ' not in '), ('⊆', ' subset '), ('⊂', ' strict subset '), ('∪', ' union '),
       ('∩', ' intersection '), ('∀', ' for all '), ('∃', ' exists '), ('→', ' implies '), ('↔', ' if and only if '),
       ('¬', ' not '), ('∧', ' and '), ('∨', ' or '), ('√', ' square root '), ('π', ' pi '), ('∞', ' infinity '),
       ('‖', ' norm '), ('⁻¹', ' inverse '), ('^', ' power '), ('•', ' scalar multiplication '), ('∘', ' composition '),
       ('⊤', ' top '), ('⊥', ' bottom '), ('⊔', ' supremum '), ('⊓', ' infimum '), ('ℕ', ' natural numbers '),
       ('ℤ', ' integers '), ('ℚ', ' rationals '), ('ℝ', ' real numbers '), ('ℂ', ' complex numbers '), ("''", ' image '),
       ('⁻¹\'', ' preimage '), ('!', ' factorial '), ('𝓝', ' neighborhood '), ('∂', ' derivative ')]


def split_ident(s):
    out = []
    for comp in re.split(r'[._\']', s):
        if not comp:
            continue
        for p in re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|[^\W\d_]+', comp):
            out.append(p)
    return out


def humanize(word):
    w = word.lower()
    return WORDS.get(w, word)


def humanize_name(name):
    parts = []
    for comp in name.split('.'):
        lc = comp.lower()
        if lc in WORDS:
            parts.append(WORDS[lc]); continue
        parts.extend(humanize(p) for p in split_ident(comp))
    return ' '.join(parts)


def verbalize(stmt):
    if not stmt:
        return ''
    s = stmt
    for a, b in SYM:
        s = s.replace(a, b)
    toks = []
    for t in re.findall(r"[A-Za-z_][\w.']*|\d+", s):
        if len(t) <= 1 and not t.isdigit():
            continue
        if '.' in t or '_' in t or any(c.isupper() for c in t[1:]):
            toks.append(humanize_name(t))
        else:
            toks.append(humanize(t))
    return ' '.join(toks)


def informal(name, statement, doc, aliases=()):
    parts = [humanize_name(name)]
    if aliases:
        parts.append('. '.join(aliases))
    if doc:
        d = re.sub(r'`([^`]*)`', lambda m: humanize_name(m.group(1)) if re.match(r'^[\w.]+$', m.group(1)) else verbalize(m.group(1)), doc)
        d = re.sub(r'\$[^$]*\$', lambda m: verbalize(m.group(0)), d)
        parts.append(d[:600])
    if statement:
        parts.append(verbalize(statement)[:600])
    return '. '.join(p for p in parts if p)


# ---------- câu tự nhiên -> mẫu phát biểu Lean (luật đơn giản, không cần LLM) ----------
FUNC = {'exponential': 'Real.exp', 'exp': 'Real.exp', 'logarithm': 'Real.log', 'log': 'Real.log', 'sine': 'Real.sin',
        'sin': 'Real.sin', 'cosine': 'Real.cos', 'cos': 'Real.cos', 'tangent': 'Real.tan', 'determinant': 'det',
        'square root': '√', 'absolute value': 'abs', 'norm': 'norm', 'trace': 'trace', 'transpose': 'transpose',
        'inverse': 'inv', 'conjugate': 'conj', 'factorial': 'factorial'}
OPW = {'sum': '+', 'addition': '+', 'plus': '+', 'product': '*', 'multiplication': '*', 'times': '*',
       'difference': '-', 'subtraction': '-', 'quotient': '/', 'division': '/'}
REL = {'nonnegative': '0 ≤ {}', 'positive': '0 < {}', 'nonzero': '{} ≠ 0', 'negative': '{} < 0'}


def _app(f, x):
    if f == '√':
        return '√' + x
    if f == 'abs':
        return '|' + x + '|'
    if f == 'norm':
        return '‖' + x + '‖'
    if f in ('inv',):
        return x + '⁻¹'
    if f == 'factorial':
        return x + ' !'
    return '%s %s' % (f, x if ' ' not in x else '(' + x + ')')


def nl_patterns(q):
    """vài mẫu Lean có thể ứng với câu hỏi (dùng cho tìm theo cấu trúc)."""
    s = q.lower().strip().rstrip('.?')
    out = []
    fn = '|'.join(sorted(map(re.escape, FUNC), key=len, reverse=True))
    op = '|'.join(OPW)
    # "<op> is commutative/associative"
    m = re.search(r'\b(' + op + r')\b.*\bis (commutative|associative)', s)
    if m:
        o = OPW[m.group(1)]
        out.append('a %s b = b %s a' % (o, o) if m.group(2) == 'commutative' else 'a %s b %s c = a %s (b %s c)' % (o, o, o, o))
    # "<f> of a <op1> is the <op2> of <f>s"
    m = re.search(r'\b(' + fn + r')s? of (?:a |the )?(' + op + r')\b.*\b(?:is|equals) (?:the )?(' + op + r')\b', s)
    if m:
        f, o1, o2 = FUNC[m.group(1)], OPW[m.group(2)], OPW[m.group(3)]
        out.append('%s = %s %s %s' % (_app(f, 'a %s b' % o1), _app(f, 'a'), o2, _app(f, 'b')))
        out.append('%s = %s %s %s' % (_app(f, 'A %s B' % o1), _app(f, 'A'), o2, _app(f, 'B')))
    # "derivative of <f> is <g>"
    m = re.search(r'derivative of (' + fn + r') is (' + fn + r')', s)
    if m:
        out.append('deriv %s = %s' % (FUNC[m.group(1)], FUNC[m.group(2)]))
    # "square of a ... is nonnegative/positive"
    m = re.search(r'\b(square|cube|power) of .* is (' + '|'.join(REL) + r')', s)
    if m:
        e = {'square': 'a ^ 2', 'cube': 'a ^ 3', 'power': 'a ^ n'}[m.group(1)]
        out.append(REL[m.group(2)].format(e))
    # "<f> is positive/nonnegative"
    m = re.search(r'\b(' + fn + r') (?:of [a-z ]+ )?is (?:always )?(' + '|'.join(REL) + r')', s)
    if m:
        out.append(REL[m.group(2)].format(_app(FUNC[m.group(1)], 'x')))
    # "<f> of <f'> ... " không xử lý; "a prime is at least two"
    if re.search(r'prime .*at least (two|2)', s):
        out.append('(hp : Nat.Prime p) : 2 ≤ p')
    if re.search(r'triangle inequality', s) and 'absolute' in s:
        out.append('|a + b| ≤ |a| + |b|')
    if re.search(r'triangle inequality', s) and ('norm' in s or 'vector' in s):
        out.append('‖a + b‖ ≤ ‖a‖ + ‖b‖')
    return out
