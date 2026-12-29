"""Tìm theo cấu trúc: phân tích phát biểu Lean thành cây biểu thức (xấp xỉ), trừu tượng hoá biến,
sinh khoá khung (skeleton) kiểu cây phân biệt (discrimination tree) và so khớp mẫu.

Cây: ('v', k)         biến (k = số thứ tự xuất hiện; '_' là chỗ trống không ràng buộc)
     ('c', name)      hằng / số / ký hiệu không đối số
     ('a', head, args) áp dụng: head là tên hằng hoặc toán tử, args là tuple cây
"""
import re, hashlib

_IDSTART = r"[^\W\d]|[℀-⅏]"
_IDREST = r"[\w'!?℀-⅏₀-₉ₐ-ₜᵢ-ᵪⱼ]"
ATOM = rf"(?:«[^»]*»|(?:{_IDSTART}){_IDREST}*)"
SHORT_VAR = re.compile(r"^[A-Za-zα-ωΑ-Ω𝕜][₀-₉0-9'ᵢⱼ]*$")

# toán tử hai ngôi: ký hiệu -> (độ ưu tiên, kết hợp phải?)
BIN = {
    '↔': (20, False), '→': (25, True), '∨': (30, True), '∧': (35, True),
    '=': (50, False), '≠': (50, False), '<': (50, False), '≤': (50, False), '>': (50, False), '≥': (50, False),
    '∈': (50, False), '∉': (50, False), '⊆': (50, False), '⊂': (50, False), '⊇': (50, False), '∣': (50, False),
    '≡': (50, False), '≃': (25, False), '≅': (25, False), '≃ₗ': (25, False), '→+*': (25, True), '→*': (25, True),
    '→+': (25, True), '→ₗ': (25, True), '⟶': (10, True), '≫': (80, False), '⊗': (70, False),
    '∪': (65, False), '⊔': (68, False), '∩': (70, False), '⊓': (69, False), '\\': (70, False), '×ˢ': (82, False),
    '+': (65, False), '-': (65, False), '*': (70, False), '/': (70, False), '%': (70, False), '•': (73, True),
    '∘': (90, True), '^': (75, True), '×': (35, True), '⁻¹\'': (80, False), "''": (80, False), '+ᵥ': (65, False),
    '-ᵥ': (65, False), '∆': (100, False), '⬝ᵥ': (72, False), '*ᵥ': (73, False), 'ᵥ*': (73, False), '∑ᶠ': (67, False),
    '|>.': (95, False), '<|': (10, True), '|>': (10, False), '$': (10, True), '∗': (70, False), '⋆': (70, False),
    '≪': (50, False), '=ᶠ[': (50, False), '≤ᶠ[': (50, False),
}
PREFIX = {'¬': 40, '-': 75, '√': 100, '↑': 1024, '⇑': 1024, '!': 100, '∂': 100}
POSTFIX = {'⁻¹': 'inv', '!': 'factorial', 'ᶜ': 'compl', 'ᵀ': 'transpose', 'ᴴ': 'conjTranspose', '†': 'dagger', '⋆': 'star'}
BINDERS = {'∀', '∃', '∃!', '∑', '∏', '⨆', '⨅', '⋃', '⋂', 'λ', 'fun', '∫', '∫⁻', '∮', '∑\'', '∏\''}
BRACKETS = {'|': '|', '‖': '‖', '⌊': '⌋', '⌈': '⌉', '⌊₊': '⌋₊', '⌈₊': '⌉₊', '‖₊': '‖₊', '⟪': '⟫'}
BRACKET_NAME = {'|': 'abs', '‖': 'norm', '⌊': 'floor', '⌈': 'ceil', '⌊₊': 'nat_floor', '⌈₊': 'nat_ceil', '‖₊': 'nnnorm', '⟪': 'inner'}
CANON = {'Real.sqrt': 'sqrt', 'NNReal.sqrt': 'sqrt', 'Finset.sum': '∑', 'Finset.prod': '∏', 'Nat.factorial': 'factorial',
         'HAdd.hAdd': '+', 'HMul.hMul': '*', 'HSub.hSub': '-', 'HDiv.hDiv': '/', 'HPow.hPow': '^', 'Eq': '=', 'Ne': '≠',
         'Dvd.dvd': '∣', 'abs': 'abs', 'Inv.inv': 'inv', 'Neg.neg': 'neg', 'Not': '¬', 'And': '∧', 'Or': '∨', 'Iff': '↔'}

OPS = sorted(set(list(BIN) + list(PREFIX) + list(POSTFIX) + list(BRACKETS) + list(BRACKETS.values()) +
                 [',', '(', ')', '[', ']', '{', '}', '⟨', '⟩', ':', '=>', '↦', '·', '@', '..', '.', '∈', '⦃', '⦄', '∫⁻', '∑\'', '∏\'', '∃!']),
             key=len, reverse=True)
TOK_RE = re.compile(r'\s+|(\d+(?:\.\d+)?)|(' + ATOM + r'(?:\.' + ATOM + r')*)|(' + '|'.join(re.escape(o) for o in OPS) + r')|(\S)')


def tokenize(s):
    out = []
    for m in TOK_RE.finditer(s):
        if m.group(1):
            out.append(('num', m.group(1)))
        elif m.group(2):
            out.append(('id', m.group(2)))
        elif m.group(3):
            out.append(('op', m.group(3)))
        elif m.group(4):
            out.append(('op', m.group(4)))
    return out


class Parser:
    def __init__(self, toks, locals_=()):
        self.t = toks
        self.i = 0
        self.locals = set(locals_)
        self.bound = []
        self.open_br = []

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else ('eof', '')

    def take(self):
        tok = self.peek(); self.i += 1; return tok

    def expect(self, v):
        if self.peek()[1] == v:
            self.i += 1
            return True
        return False

    def is_var(self, name):
        base = name.split('.')[0]
        return name in self.bound or base in self.bound or name in self.locals or base in self.locals or name == '_' \
            or name.startswith('?')

    def leaf(self, kind, v):
        if kind == 'num':
            return ('c', v)
        if self.is_var(v) or (SHORT_VAR.match(v) and v not in ('π', 'e', 'I')):
            base = v.split('.')
            if len(base) > 1 and (base[0] in self.bound or base[0] in self.locals):
                # h.trans / x.1 : chiếu từ biến
                return ('a', '.' + '.'.join(base[1:]), (('v', base[0]),))
            return ('v', v)
        n = CANON.get(v, v)
        return ('c', n)

    def atom_start(self):
        k, v = self.peek()
        if k in ('id', 'num'):
            return True
        if v in ('|', '‖') and v in self.open_br:
            return False
        return v in ('(', '⟨', '[', '{', '|', '‖', '⌊', '⌈', '⌊₊', '⌈₊', '‖₊', '⟪', '↑', '⇑', '√', '@', '·') or v in BINDERS

    def parse_binder_names(self):
        names = []
        while True:
            k, v = self.peek()
            if k == 'id' and v not in ('in',):
                names.append(v); self.i += 1
            elif v in ('(', '{', '[', '⦃', '⟨'):
                # (x y : T) hoặc ⟨a, b⟩
                depth = 0
                while True:
                    k2, v2 = self.take()
                    if v2 in ('(', '{', '[', '⦃', '⟨'):
                        depth += 1
                    elif v2 in (')', '}', ']', '⦄', '⟩'):
                        depth -= 1
                        if depth == 0:
                            break
                    elif k2 == 'id' and depth == 1 and self.peek()[1] in (':', ',', ')', '⟩', '}', ']', '⦄') or (k2 == 'id' and depth == 1 and self.peek()[0] == 'id'):
                        names.append(v2)
                    if k2 == 'eof':
                        break
            elif v == '_':
                self.i += 1
            else:
                break
        return names

    def parse_binder(self, head):
        names = self.parse_binder_names()
        dom = None
        # ∑ x ∈ s, ...   ∀ x > 0, ...   ∀ x : T, ...
        k, v = self.peek()
        if v in ('∈', '<', '≤', '>', '≥', '∉', '⊆', '≠'):
            op = v; self.i += 1
            self.bound.extend(names)
            dom = ('a', op, (('v', names[0] if names else '_'), self.parse(55)))
        elif v == ':':
            self.i += 1
            self.parse(30)  # kiểu: bỏ qua
            self.bound.extend(names)
        else:
            self.bound.extend(names)
        if head in ('fun', 'λ'):
            if not (self.expect('=>') or self.expect('↦')):
                self.expect(',')
        else:
            self.expect(',')
        body = self.parse(67 if head in ('∑', '∏', '∑\'', '∏\'', '∫', '∫⁻', '∮') else 0)
        args = tuple(('v', n) for n in names) + ((dom,) if dom else ()) + (body,)
        hname = {'λ': 'fun', '∫⁻': '∫⁻'}.get(head, head)
        return ('a', 'bind' + hname, args)

    def primary(self):
        k, v = self.take()
        if k in ('id', 'num'):
            if v in BINDERS:
                return self.parse_binder(v)
            return self.leaf(k, v)
        if v in BINDERS:
            return self.parse_binder(v)
        if v == '(':
            if self.peek()[1] == ')':
                self.i += 1; return ('c', '()')
            e = self.parse(0)
            items = [e]
            while self.expect(','):
                items.append(self.parse(0))
            if self.expect(':'):
                self.parse(0)
            self.expect(')')
            return e if len(items) == 1 else ('a', 'tuple', tuple(items))
        if v == '⟨':
            items = []
            while self.peek()[1] not in ('⟩', '') and self.peek()[0] != 'eof':
                items.append(self.parse(0))
                if not self.expect(','):
                    break
            self.expect('⟩')
            return ('a', 'anon', tuple(items))
        if v in ('[', '{'):
            close = ']' if v == '[' else '}'
            items = []
            while self.peek()[1] != close and self.peek()[0] != 'eof':
                items.append(self.parse(0))
                if self.peek()[1] in ('|', '//'):
                    self.i += 1
                if not self.expect(','):
                    if self.peek()[1] != close:
                        self.i += 1
                    else:
                        break
            self.expect(close)
            return ('a', 'list' if v == '[' else 'setOf', tuple(items))
        if v in BRACKETS:
            close = BRACKETS[v]
            self.open_br.append(close)
            e = self.parse(0)
            items = [e]
            while self.expect(','):
                items.append(self.parse(0))
            self.open_br.pop()
            self.expect(close)
            return ('a', BRACKET_NAME[v], tuple(items))
        if v in ('↑', '⇑', '@', '·'):
            return self.parse(1024) if v != '·' else ('c', '·')
        if v in PREFIX:
            e = self.parse(PREFIX[v])
            return ('a', {'-': 'neg', '√': 'sqrt'}.get(v, v), (e,))
        return ('c', v)

    def parse(self, prec):
        if self.peek()[0] == 'eof':
            return ('c', '?')
        left = self.primary()
        while True:
            k, v = self.peek()
            if k == 'eof' or v in (')', ']', '}', '⟩', ',', ':', '=>', '↦', '|', '‖', '⌋', '⌉', '⌋₊', '⌉₊', '‖₊', '⟫', ':=', '⦄'):
                break
            if v in POSTFIX and k == 'op' and not (v == '!' and self.peek(1)[0] in ('id', 'num')):
                self.i += 1
                left = ('a', POSTFIX[v], (left,))
                continue
            if v in BIN and k == 'op':
                p, right = BIN[v]
                if p < prec or (p == prec and not right):
                    break
                self.i += 1
                if v == '=ᶠ[' or v == '≤ᶠ[':
                    self.parse(0); self.expect(']')
                rhs = self.parse(p if right else p + 1)
                left = ('a', v, (left, rhs))
                continue
            if self.atom_start() and prec < 1024:
                # áp dụng hàm
                args = []
                while self.atom_start() and self.peek()[1] not in BINDERS:
                    args.append(self.primary_app())
                if not args:
                    break
                if left[0] == 'c':
                    left = ('a', left[1], tuple(args))
                elif left[0] == 'a' and left[1] not in BIN and left[1] not in ('neg',) and not left[1].startswith('bind') \
                        and left[1] not in BRACKET_NAME.values():
                    left = ('a', left[1], left[2] + tuple(args))
                else:
                    left = ('a', '@app', (left,) + tuple(args))
                continue
            break
        return left

    def primary_app(self):
        # đối số của áp dụng: nguyên tử + hậu tố
        e = self.primary()
        while self.peek()[1] in POSTFIX and self.peek()[0] == 'op' and self.peek()[1] != '!':
            e = ('a', POSTFIX[self.take()[1]], (e,))
        return e


def parse_expr(s, locals_=()):
    try:
        p = Parser(tokenize(s), locals_)
        return p.parse(0)
    except (RecursionError, IndexError):
        return None


def canon(t):
    """Đánh số lại biến theo thứ tự xuất hiện -> chuỗi chuẩn."""
    names = {}
    out = []
    def go(x):
        if x[0] == 'v':
            if x[1] == '_' or x[1] == '?_':
                out.append('_')
            else:
                if x[1] not in names:
                    names[x[1]] = len(names)
                out.append('?%d' % names[x[1]])
        elif x[0] == 'c':
            out.append(norm_const(x[1]))
        else:
            out.append('(' + norm_const(x[1]))
            for a in x[2]:
                out.append(' '); go(a)
            out.append(')')
    go(t)
    return ''.join(out)


def norm_const(n):
    n = CANON.get(n, n)
    return n.rsplit('.', 1)[-1] if '.' in n and not n.startswith('.') else n


def skeleton(t, d):
    """Khung đến độ sâu d: biến -> '*'."""
    if t[0] == 'v':
        return '*'
    if t[0] == 'c':
        return norm_const(t[1])
    if d <= 1:
        return '%s/%d' % (norm_const(t[1]), len(t[2]))
    return '%s(%s)' % (norm_const(t[1]), ','.join(skeleton(a, d - 1) for a in t[2]))


def var_depth(t, d=0):
    """độ sâu nhỏ nhất của biến trong cây (inf nếu không có)."""
    if t[0] == 'v':
        return d
    if t[0] == 'c':
        return 10 ** 9
    return min([var_depth(a, d + 1) for a in t[2]] + [10 ** 9])


def subterms(t):
    yield t
    if t[0] == 'a':
        for a in t[2]:
            yield from subterms(a)


def final_target(t):
    """bỏ chuỗi ∀/→ để lấy kết luận cuối (dùng kiểu apply)."""
    while t[0] == 'a' and (t[1] == '→' or t[1] == 'bind∀'):
        t = t[2][-1]
    return t


def size(t):
    return 1 if t[0] != 'a' else 1 + sum(size(a) for a in t[2])


def match(p, t, env):
    """khớp mẫu p vào cây t (biến của p khớp mọi cây con, nhất quán)."""
    if p[0] == 'v':
        if p[1] in ('_', '?_'):
            return True
        if p[1] in env:
            return env[p[1]] == t
        env[p[1]] = t
        return True
    if p[0] == 'c':
        return t[0] == 'c' and norm_const(p[1]) == norm_const(t[1])
    if t[0] != 'a':
        return False
    # bậc cao: (?f x y) khớp (g a x y) với ?f := (g a)
    if p[1] == '@app' and p[2] and p[2][0][0] == 'v' and t[1] != '@app':
        fargs = p[2][1:]
        k = len(t[2]) - len(fargs)
        if k >= 0:
            head = ('c', t[1]) if k == 0 else ('a', t[1], t[2][:k])
            env2 = dict(env)
            if match(p[2][0], head, env2) and all(match(a, b, env2) for a, b in zip(fargs, t[2][k:])):
                env.clear(); env.update(env2)
                return True
        return False
    if norm_const(p[1]) != norm_const(t[1]) or len(p[2]) != len(t[2]):
        return False
    return all(match(a, b, env) for a, b in zip(p[2], t[2]))


def to_json(t):
    if t[0] == 'a':
        return [t[1], [to_json(a) for a in t[2]]]
    return t[1] if t[0] == 'c' else {'v': t[1]}


def from_json(j):
    if isinstance(j, list):
        return ('a', j[0], tuple(from_json(a) for a in j[1]))
    if isinstance(j, dict):
        return ('v', j['v'])
    return ('c', j)


def index_keys(t):
    """Khoá chỉ mục cho một kết luận: E (chính xác), R1-3 (gốc), T1-3 (đích cuối), S1-3 (mọi cây con)."""
    t = strip_forall(t)
    keys = set()
    keys.add('E' + hashlib.blake2b(canon(t).encode(), digest_size=12).hexdigest())
    for d in (1, 2, 3):
        keys.add('R%d%s' % (d, skeleton(t, d)))
    ft = final_target(t)
    if ft is not t:
        for d in (1, 2, 3):
            keys.add('T%d%s' % (d, skeleton(ft, d)))
    for s in subterms(t):
        if s[0] == 'a':
            for d in (1, 2, 3):
                keys.add('S%d%s' % (d, skeleton(s, d)))
    return keys


def query_key(p, kind):
    """khoá tra cứu chọn lọc nhất có thể cho mẫu p (kind: R/T/S)."""
    vd = var_depth(p)
    if p[0] != 'a':
        return None
    d = min(3, vd)
    if d < 1:
        return None
    return '%s%d%s' % (kind, d, skeleton(p, d))


def generalize_keys(t, kind='R', d=2):
    """dùng cho chế độ 'goal': phát sinh khoá với các nút con thay bằng '*' (định lý tổng quát hơn vẫn khớp)."""
    if t[0] != 'a':
        return []
    kids = t[2]
    out = []
    n = len(kids)
    if n > 5:
        return ['%s1%s/%d' % (kind, norm_const(t[1]), n)]
    for mask in range(1 << n):
        parts = []
        for j, a in enumerate(kids):
            if mask >> j & 1 or a[0] == 'v':
                parts.append('*')
            elif a[0] == 'c':
                parts.append(norm_const(a[1]))
            else:
                parts.append('%s/%d' % (norm_const(a[1]), len(a[2])))
        out.append('%s2%s(%s)' % (kind, norm_const(t[1]), ','.join(parts)))
    out.append('%s1%s/%d' % (kind, norm_const(t[1]), n))
    return out


# ---------- dạng chuẩn (normal form) ----------
COMM = {'+', '*', '∧', '∨', '↔', '=', '≠', '∪', '∩', '⊔', '⊓', 'gcd', 'lcm', 'max', 'min', 'inner', 'dist', 'Coprime', 'Disjoint'}
ASSOC = {'+', '*', '∧', '∨', '∪', '∩', '⊔', '⊓', '∘', '++'}
FLIP = {'>': '<', '≥': '≤', '⊇': '⊆'}


def _blind(t):
    if t[0] == 'v':
        return '?'
    if t[0] == 'c':
        return norm_const(t[1])
    return '(' + norm_const(t[1]) + ' ' + ' '.join(_blind(a) for a in t[2]) + ')'


def strip_forall(t):
    """∀ x, P -> P ;  ∀ x > 0, P -> (x > 0) → P"""
    while t[0] == 'a' and t[1] == 'bind∀':
        body = t[2][-1]
        dom = [a for a in t[2][:-1] if a[0] != 'v']
        t = ('a', '→', (dom[0], body)) if dom else body
    return t


def _normalize1(t, sym, key):
    if t[0] != 'a':
        return t
    h = norm_const(t[1])
    args = tuple(_normalize1(a, sym, key) for a in t[2])
    if h in FLIP and len(args) == 2:
        h, args = FLIP[h], (args[1], args[0])
    if h in ASSOC:
        flat = []
        for a in args:
            if a[0] == 'a' and norm_const(a[1]) == h:
                flat.extend(a[2])
            else:
                flat.append(a)
        args = tuple(flat)
    if h in COMM and (sym or h not in ('=', '↔', '≠')):
        args = tuple(sorted(args, key=key))
    return ('a', h, args)


def _numbered(t):
    names = {}
    def go(x):
        if x[0] == 'v':
            if x[1] not in names:
                names[x[1]] = len(names)
        elif x[0] == 'a':
            for a in x[2]:
                go(a)
    go(t)
    return names


def normalize(t, sym=True):
    """dạng chuẩn: bỏ ∀ đầu, đổi > thành <, làm phẳng phép kết hợp, sắp xếp đối số phép giao hoán
    (sym=True: cả =, ↔); lặp để thứ tự không phụ thuộc tên biến."""
    t = strip_forall(t)
    cur = _normalize1(t, sym, _blind)
    for _ in range(3):
        names = _numbered(cur)
        def key(x, names=names):
            return (_blind(x), _canon_with(x, names))
        nxt = _normalize1(cur, sym, key)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _canon_with(t, names):
    if t[0] == 'v':
        return '?%d' % names.get(t[1], 99)
    if t[0] == 'c':
        return norm_const(t[1])
    return '(' + norm_const(t[1]) + ' ' + ' '.join(_canon_with(a, names) for a in t[2]) + ')'


def normalize_old(t, sym=True):
    """dạng chuẩn: đổi > thành <, làm phẳng phép kết hợp, sắp xếp đối số phép giao hoán (sym=True: cả =, ↔)."""
    if t[0] != 'a':
        return t
    # ∀ x, P  ->  P (biến tự do);  ∀ x > 0, P  ->  (x > 0) → P
    while t[0] == 'a' and t[1] == 'bind∀':
        body = t[2][-1]
        dom = [a for a in t[2][:-1] if a[0] != 'v']
        t = ('a', '→', (dom[0], body)) if dom else body
        if t[0] != 'a':
            return t
    h = norm_const(t[1])
    args = tuple(normalize(a, sym) for a in t[2])
    if h in FLIP and len(args) == 2:
        h, args = FLIP[h], (args[1], args[0])
    if h in ASSOC:
        flat = []
        for a in args:
            if a[0] == 'a' and norm_const(a[1]) == h:
                flat.extend(a[2])
            else:
                flat.append(a)
        args = tuple(flat)
    if h in COMM and (sym or h not in ('=', '↔', '≠')):
        args = tuple(sorted(args, key=_blind))
    return ('a', h, args)


def nf_hash(t, hyps=()):
    """băm của dạng chuẩn: kết luận + tập giả thiết (không phụ thuộc thứ tự, tên biến)."""
    n = normalize(t)
    hs = sorted((normalize(x) for x in hyps), key=_blind)
    s = canon(('a', '⊢', tuple(hs) + (n,)))
    return hashlib.blake2b(s.encode(), digest_size=12).hexdigest()


BINDER_GROUP = re.compile(r'([({\[⦃])')


def split_signature(sig):
    """(binders) : kết luận -> (danh sách (tên, kiểu) của binder, chuỗi kết luận)."""
    binders = []
    i, n = 0, len(sig)
    while i < n:
        while i < n and sig[i] in ' \n\t':
            i += 1
        if i >= n or sig[i] not in '({[⦃':
            break
        open_, depth, j = sig[i], 0, i
        while j < n:
            c = sig[j]
            if c in '({[⦃⟨':
                depth += 1
            elif c in ')}]⦄⟩':
                depth -= 1
                if depth == 0:
                    break
            j += 1
        inner = sig[i + 1:j]
        if open_ == '(' and not re.search(r'^[^()]*?(?<![:=]):(?![=:])', inner):
            break  # (a + b) * c ... là biểu thức, không phải binder
        if ':' in inner and open_ != '[':
            names, typ = inner.split(':', 1)
            binders.append((names.split(), typ.strip(), open_))
        else:
            binders.append(([], inner.strip(), open_))
        i = j + 1
    rest = sig[i:].strip()
    if rest.startswith(':'):
        rest = rest[1:]
    return binders, rest.strip()


PROP_HINT = re.compile(r'[=≠<>≤≥∣∈∉⊆⊂↔∧∨¬]|\b(?:Is[A-Z]\w*|Continuous\w*|Differentiable\w*|Tendsto|Monotone|Antitone|StrictMono|Injective|Surjective|Bijective|Prime|Irreducible|Squarefree|Even|Odd|Nonempty|Finite|Infinite|Countable|Measurable\w*|Integrable\w*|HasDerivAt\w*|Summable|HasSum|Disjoint|Coprime)\b')


def eta(t):
    """fun x => f x  ->  f ;  fun x => f x ∘ g x  ->  f ∘ g (phép toán từng điểm) — để hai cách viết khớp nhau."""
    if t[0] != 'a':
        return t
    t = ('a', t[1], tuple(eta(a) for a in t[2]))
    if t[1] == 'bindfun' and len(t[2]) == 2 and t[2][0][0] == 'v':
        x, body = t[2]
        def strip(e):
            if e[0] == 'a' and e[2] and e[2][-1] == x and x not in [y for a in e[2][:-1] for y in subterms(a)]:
                if e[1] == '@app':
                    return e[2][0] if len(e[2]) == 2 else ('a', '@app', e[2][:-1])
                return ('c', e[1]) if len(e[2]) == 1 else ('a', e[1], e[2][:-1])
            return None
        f = strip(body)
        if f is not None:
            return f
        if body[0] == 'a' and body[1] in ('+', '*', '-', '/', '•') and len(body[2]) == 2:
            a, b = strip(body[2][0]), strip(body[2][1])
            if a is not None and b is not None:
                return ('a', body[1], (a, b))
    return t


def parse_statement(sig, extra_locals=()):
    """trả về (cây kết luận, [cây giả thiết], tập biến cục bộ)."""
    binders, concl = split_signature(sig)
    locals_ = set(extra_locals)
    hyps_src = []
    for names, typ, br in binders:
        locals_.update(names)
        if names and (PROP_HINT.search(typ) or names[0].startswith('h')) and br in '(⦃{' and not re.match(r'^(Type|Sort|ℕ|ℤ|ℝ|ℂ|ℚ)\b', typ):
            hyps_src.append(typ)
    # biến bị ∀ ở đầu kết luận vẫn được parser coi là bound
    t = parse_expr(concl, locals_)
    hyps = [h for h in (parse_expr(x, locals_) for x in hyps_src) if h is not None]
    if t is not None:
        t = eta(t)
    hyps = [eta(h) for h in hyps]
    return t, hyps, locals_


# ---------- in cây ra chuỗi, thay biến (dùng cho suy ngược) ----------
INFIX = set(BIN) | {'∣', '∘'}


def render(t):
    if t[0] == 'v':
        return '?' + str(t[1]) if not str(t[1]).startswith('?') else str(t[1])
    if t[0] == 'c':
        return str(t[1])
    h, args = t[1], t[2]
    if h in INFIX and len(args) == 2:
        return '(%s %s %s)' % (render(args[0]), h, render(args[1]))
    if h in ('+', '*', '∧', '∨', '∪', '∩', '⊔', '⊓') and len(args) > 2:
        return '(' + (' %s ' % h).join(render(a) for a in args) + ')'
    if h == 'neg' and len(args) == 1:
        return '-' + render(args[0])
    if h in ('abs', 'norm') and len(args) == 1:
        b = '|' if h == 'abs' else '‖'
        return b + render(args[0]) + b
    if h.startswith('bind'):
        return '(%s %s, %s)' % (h[4:], ' '.join(render(a) for a in args[:-1]), render(args[-1]))
    if h.startswith('.') and args:
        return render(args[0]) + h + ''.join(' ' + render(a) for a in args[1:])
    return '(' + h + ''.join(' ' + render(a) for a in args) + ')'


def subst(t, env):
    if t[0] == 'v':
        return env.get(t[1], t)
    if t[0] == 'c':
        return t
    return ('a', t[1], tuple(subst(a, env) for a in t[2]))


def specificity(t):
    """số nút hằng/đầu hằng (không tính áp dụng biến, chỗ trống) — mẫu càng cụ thể càng lớn."""
    if t[0] == 'v':
        return 0
    if t[0] == 'c':
        return 1
    return (0 if t[1] == '@app' else 1) + sum(specificity(a) for a in t[2])
