"""Quét mã nguồn Lean 4 (Mathlib) không cần biên dịch: trích khai báo, docstring,
phát biểu, mã nguồn, ngữ cảnh (namespace/open/variable) và import."""
import re, bisect

KEYWORDS_DECL = ('theorem', 'lemma', 'def', 'abbrev', 'instance', 'structure', 'class',
                 'inductive', 'opaque', 'axiom', 'alias', 'irreducible_def', 'example')
MODIFIERS = ('private', 'protected', 'noncomputable', 'nonrec', 'partial', 'unsafe', 'public', 'meta')

# ký tự định danh Lean (xấp xỉ)
_IDSTART = r"[^\W\d]|[℀-⅏]"
_IDREST = r"[\w'!?℀-⅏₀-₉ₐ-ₜᵢ-ᵪⱼ]"
ATOM = rf"(?:«[^»]*»|(?:{_IDSTART}){_IDREST}*)"
IDENT_RE = re.compile(rf"(?<![\w'.℀-⅏₀-₉])@?({ATOM}(?:\.{ATOM})*)")
LAMBDA_LIKE = {'λ', 'Π', 'Σ'}


def mask(text):
    """Trả về (masked, docs): masked giữ nguyên độ dài/xuống dòng nhưng thay comment/chuỗi
    bằng dấu cách; docs = list (start, end, kind, content) cho /-- và /-!."""
    out = list(text)
    docs = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == '-' and text.startswith('--', i):
            j = text.find('\n', i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = ' '
            i = j
        elif c == '/' and text.startswith('/-', i):
            kind = None
            if text.startswith('/--', i) and not text.startswith('/---', i):
                kind = 'doc'
            elif text.startswith('/-!', i):
                kind = 'mod'
            depth = 0
            j = i
            while j < n:
                if text.startswith('/-', j):
                    depth += 1; j += 2
                elif text.startswith('-/', j):
                    depth -= 1; j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            for k in range(i, j):
                if out[k] != '\n':
                    out[k] = ' '
            if kind:
                docs.append((i, j, kind, text[i + 3:j - 2].strip()))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == '\\' else 1
            j = min(j + 1, n)
            for k in range(i, j):
                if out[k] != '\n':
                    out[k] = ' '
            i = j
        elif c == "'" and i + 2 < n and (i == 0 or not re.match(_IDREST, text[i - 1])):
            # literal ký tự 'a' hoặc '\n'
            m = re.match(r"'(?:\\.|[^'\\\n])'", text[i:i + 6])
            if m:
                for k in range(i, i + m.end()):
                    out[k] = ' '
                i += m.end()
            else:
                i += 1
        else:
            i += 1
    return ''.join(out), docs


def split_top(s, stops):
    """Vị trí đầu tiên của một trong `stops` ở độ sâu ngoặc 0 (trong chuỗi đã mask)."""
    depth = 0
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in '([{⟨⦃⟪⁅':
            depth += 1
        elif c in ')]}⟩⦄⟫⁆':
            depth = max(0, depth - 1)
        elif depth == 0:
            for st in stops:
                if s.startswith(st, i):
                    if st[0].isalpha():
                        # cần ranh giới từ
                        a = s[i - 1] if i else ' '
                        b = s[i + len(st)] if i + len(st) < n else ' '
                        if re.match(_IDREST, a) or re.match(_IDREST, b):
                            continue
                    if st == '|' and not (i == 0 or s[i - 1] in ' \n'):
                        continue
                    if st == '\n|' or st == '|':
                        pass
                    return i, st
        i += 1
    return -1, None


def norm_ws(s):
    return re.sub(r'\s+', ' ', s).strip()


def strip_attrs(s):
    """Tách các khối @[...] ở đầu. Trả về (attrs_text, rest_offset)."""
    attrs = []
    i = 0
    while True:
        while i < len(s) and s[i] in ' \n\t':
            i += 1
        if s.startswith('@[', i):
            depth = 0
            j = i
            while j < len(s):
                if s[j] == '[':
                    depth += 1
                elif s[j] == ']':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            attrs.append(s[i + 2:j])
            i = j + 1
        else:
            return attrs, i


SCOPE_RE = re.compile(r'^(?:@\[[^\]]*\]\s*)?(?:public\s+|noncomputable\s+|private\s+)*(namespace|section|end|mutual)\b\s*([^\s]*)')


def parse_file(text):
    masked, docs = mask(text)
    doc_ends = [d[1] for d in docs]
    lines_m = masked.split('\n')
    # offset của từng dòng
    offs = [0]
    for ln in lines_m:
        offs.append(offs[-1] + len(ln) + 1)

    # điểm bắt đầu lệnh: dòng có ký tự đầu ở cột 0 trong bản đã mask
    starts = []
    for li, ln in enumerate(lines_m):
        if ln and not ln[0].isspace():
            starts.append(offs[li])
        elif ln.strip() and text[offs[li]:offs[li] + 3] in ('/--', '/-!'):
            # docstring cùng dòng với lệnh
            k = len(ln) - len(ln.lstrip())
            starts.append(offs[li] + k)
    starts.append(len(text))

    module_doc = '\n\n'.join(d[3] for d in docs if d[2] == 'mod')
    imports = []
    decls = []
    # stack phạm vi: list of dict(kind, name, ns_parts, opens, vars)
    stack = [dict(kind='root', name='', ns=[], opens=[], vars=[])]
    pending_attrs = []
    pending_open_in = []

    def cur_ns():
        ns = []
        for sc in stack:
            ns += sc['ns']
        return ns

    def all_opens():
        o = []
        for sc in stack:
            o += sc['opens']
        return o

    def all_vars():
        v = []
        for sc in stack:
            v += sc['vars']
        return v

    for si in range(len(starts) - 1):
        a, b = starts[si], starts[si + 1]
        cm = masked[a:b]
        src = text[a:b]
        head = cm.lstrip()
        if not head:
            continue
        first = head.split(None, 1)[0]
        line_no = text.count('\n', 0, a) + 1
        # import
        mi = re.match(r'^(?:public\s+)?(?:meta\s+)?import\s+(.+)', head)
        if mi and not decls:
            pub = head.startswith('public')
            for nm in mi.group(1).split():
                imports.append((nm, pub))
            continue
        if first in ('module', 'prelude'):
            continue
        ms = SCOPE_RE.match(head)
        if ms and not head.startswith('@[') or (ms and ms.group(1) in ('section', 'namespace')):
            kw, arg = ms.group(1), ms.group(2)
            if kw == 'namespace':
                stack.append(dict(kind='namespace', name=arg, ns=[p for p in arg.split('.') if p], opens=[], vars=[]))
            elif kw == 'section':
                stack.append(dict(kind='section', name=arg, ns=[], opens=[], vars=[]))
            elif kw == 'mutual':
                stack.append(dict(kind='mutual', name='', ns=[], opens=[], vars=[]))
            elif kw == 'end':
                if len(stack) > 1:
                    stack.pop()
            pending_attrs = []
            continue
        mo = re.match(r'^open\s+(.*)', head, re.S)
        if mo:
            body = norm_ws(mo.group(1))
            in_form = re.search(r'\bin\s*$', body) or ' in ' in (' ' + body + ' ')
            body = re.sub(r'\bin\s*$', '', body).strip()
            names = [w for w in re.findall(ATOM + r'(?:\.' + ATOM + r')*', body)
                     if w not in ('scoped', 'hiding', 'renaming', 'in', 'Classical') or w == 'Classical']
            if re.search(r'\bin$', norm_ws(mo.group(1))):
                pending_open_in = names
            else:
                stack[-1]['opens'] += names
            continue
        if first in ('variable', 'variables'):
            stack[-1]['vars'].append(norm_ws(src))
            continue
        # docstring
        k = bisect.bisect_right(doc_ends, a + len(cm) - len(head)) - 1
        attrs, off = strip_attrs(cm)
        rest = cm[off:]
        mods = []
        rest_l = rest
        while True:
            m2 = re.match(r'\s*(' + '|'.join(MODIFIERS) + r')\b', rest_l)
            if not m2:
                break
            mods.append(m2.group(1))
            rest_l = rest_l[m2.end():]
        m3 = re.match(r'\s*(class\s+inductive|class\s+abbrev|' + '|'.join(KEYWORDS_DECL) + r')\b', rest_l)
        if not m3:
            if not rest.strip() and attrs:
                pending_attrs += attrs
            elif first == 'attribute':
                ma = re.match(r'^attribute\s*\[(.*?)\]\s*(.*)', norm_ws(head))
                if ma:
                    decls.append(dict(kind='@attribute', attrs=[ma.group(1)], targets=ma.group(2).split(),
                                      ns=cur_ns(), opens=all_opens()))
            elif first == 'insert_to_additive_translation':
                parts = head.split()
                if len(parts) >= 3:
                    decls.append(dict(kind='@translation', src=parts[1], tgt=parts[2]))
            pending_open_in = []
            continue
        attrs = pending_attrs + attrs
        pending_attrs = []
        kw = norm_ws(m3.group(1))
        after = rest_l[m3.end():]
        kw_off = a + off + (len(rest) - len(rest_l)) + m3.end()
        docstring = None
        attr_docs = {}
        kk = k
        while kk >= 0 and kk > k - 4 and docs[kk][2] == 'doc':
            pre = masked[max(0, docs[kk][0] - 400):docs[kk][0]]
            if pre.rfind('@[') > pre.rfind(']'):
                mt = re.findall(r'to_additive|to_dual', pre[pre.rfind('@['):])
                if mt:
                    attr_docs.setdefault(mt[-1], docs[kk][3])
                kk -= 1
                continue
            between = masked[docs[kk][1]:kw_off - len(m3.group(1))]
            between = re.sub(r'@\[(?:[^\[\]]|\[[^\]]*\])*\]', ' ', between)
            if set(between.split()) <= set(MODIFIERS):
                docstring = docs[kk][3]
            break
        # tên
        name = None
        mrest = after
        if kw in ('example',):
            continue
        if kw == 'instance':
            t = after.lstrip()
            if t.startswith('(priority'):
                d, j = 0, 0
                for j, ch in enumerate(t):
                    if ch == '(':
                        d += 1
                    elif ch == ')':
                        d -= 1
                        if d == 0:
                            break
                t = t[j + 1:].lstrip()
            mn = re.match(ATOM + r'(?:\.' + ATOM + r')*', t)
            if mn and mn.group(0) not in ('where',):
                name = mn.group(0)
                mrest = t[mn.end():]
            else:
                mrest = t
        elif kw == 'alias':
            t = norm_ws(after)
            mal = re.match(r'⟨\s*(.*?)\s*⟩\s*:=\s*(\S+)', t)
            if mal:
                nm = [x.strip() for x in mal.group(1).split(',')]
                for x, suf in zip(nm, ('mp', 'mpr')):
                    if x and x != '_':
                        decls.append(dict(kind='alias', name=x, ns=cur_ns(), opens=all_opens() + pending_open_in,
                                          vars=all_vars(), statement='', target=mal.group(2), target_suffix=suf,
                                          attrs=attrs, mods=mods, doc=docstring, src=src.rstrip(), line=line_no,
                                          end_line=line_no + src.rstrip().count('\n'), body=t, sig=''))
            else:
                mal = re.match(r'(\S+)\s*:=\s*(\S+)', t)
                if mal:
                    decls.append(dict(kind='alias', name=mal.group(1), ns=cur_ns(), opens=all_opens() + pending_open_in,
                                      vars=all_vars(), statement='', target=mal.group(2), target_suffix=None,
                                      attrs=attrs, mods=mods, doc=docstring, src=src.rstrip(), line=line_no,
                                      end_line=line_no + src.rstrip().count('\n'), body=t, sig=''))
            pending_open_in = []
            continue
        else:
            t = after.lstrip()
            mn = re.match(ATOM + r'(?:\.' + ATOM + r')*', t)
            if not mn:
                pending_open_in = []
                continue
            name = mn.group(0)
            mrest = t[mn.end():]
        # phát biểu / thân
        if kw in ('structure', 'class', 'class inductive', 'inductive'):
            p, st = split_top(mrest, ['where', ':=', '\n|', ' |', 'deriving'])
        else:
            p, st = split_top(mrest, [':=', 'where', '\n|', '\n  |'])
        sig = mrest if p < 0 else mrest[:p]
        body = '' if p < 0 else mrest[p:]
        d = dict(kind=kw, name=name, ns=cur_ns(), opens=all_opens() + pending_open_in, vars=all_vars(),
                 sig=sig, statement=norm_ws(sig), body=body, attrs=attrs, mods=mods, doc=docstring, attr_docs=attr_docs,
                 src=src.rstrip(), line=line_no, end_line=line_no + src.rstrip().count('\n'))
        decls.append(d)
        # trường của structure/class, constructor của inductive
        if kw in ('structure', 'class') and st == 'where':
            body_off = b - len(body)
            fields = []
            pos = body_off
            lines_b = body.split('\n')
            cur = None
            for ln in lines_b:
                mf = re.match(r'^  (?:protected\s+|private\s+)?(' + ATOM + r')\s*(::|:|\(|\{|\[|⦃|:=)', ln)
                if mf and not ln.startswith('   '):
                    fn = mf.group(1)
                    fdoc = None
                    kq = bisect.bisect_right(doc_ends, pos) - 1
                    if kq >= 0 and docs[kq][1] > body_off and not masked[docs[kq][1]:pos].strip():
                        fdoc = docs[kq][3]
                    if mf.group(2) == '::':
                        cur = None
                        fields.append(['constructor', fn, '', fdoc])
                    else:
                        cur = ['field', fn, ln.strip(), fdoc]
                        fields.append(cur)
                elif cur is not None and ln.startswith('    ') and ln.strip():
                    cur[2] += ' ' + ln.strip()
                elif ln.strip():
                    cur = None
                pos += len(ln) + 1
            for f in fields:
                f[2] = norm_ws(f[2])
            if not any(f[0] == 'constructor' for f in fields):
                fields.append(['constructor', 'mk', '', None])
            d['children'] = fields
        elif kw in ('inductive', 'class inductive'):
            body_off = b - len(body)
            fields = []
            pos = body_off
            for ln in body.split('\n'):
                mf = re.match(r'^\s*\|\s*(?:(?:protected|private)\s+)?(' + ATOM + r')(.*)', ln)
                if mf:
                    fdoc = None
                    kq = bisect.bisect_right(doc_ends, pos) - 1
                    if kq >= 0 and docs[kq][1] > body_off and not masked[docs[kq][1]:pos].strip():
                        fdoc = docs[kq][3]
                    fields.append(['constructor', mf.group(1), norm_ws(mf.group(2)), fdoc])
                pos += len(ln) + 1
            d['children'] = fields
        pending_open_in = []
    return dict(imports=imports, module_doc=module_doc, decls=decls, masked=masked)


# ---------- to_additive: đoán tên (port từ Mathlib/Tactic/Translate) ----------
NAME_DICT = {
    "one": ["Zero"], "mul": ["Add"], "smul": ["VAdd"], "inv": ["Neg"], "div": ["Sub"], "sdiv": ["VSub"],
    "prod": ["Sum"], "hmul": ["HAdd"], "hsmul": ["HVAdd"], "hdiv": ["HSub"], "hpow": ["HSMul"],
    "finprod": ["Finsum"], "tprod": ["TSum"], "pow": ["NSMul"], "npow": ["NSMul"], "zpow": ["ZSMul"],
    "mabs": ["Abs"], "monoid": ["Add", "Monoid"], "submonoid": ["Add", "Submonoid"], "group": ["Add", "Group"],
    "subgroup": ["Add", "Subgroup"], "semigroup": ["Add", "Semigroup"], "torsor": ["Add", "Torsor"],
    "magma": ["Add", "Magma"], "haar": ["Add", "Haar"], "prehaar": ["Add", "Prehaar"], "unit": ["Add", "Unit"],
    "units": ["Add", "Units"], "cyclic": ["Add", "Cyclic"], "semigrp": ["Add", "Semigrp"], "grp": ["Add", "Grp"],
    "commute": ["Add", "Commute"], "semiconj": ["Add", "Semiconj"], "conjugates": ["Add", "Conjugates"],
    "conj": ["Add", "Conj"], "commutator": ["Add", "Commutator"], "rootable": ["Divisible"],
    "zpowers": ["ZMultiples"], "powers": ["Multiples"], "multipliable": ["Summable"], "gpfree": ["APFree"],
    "quantale": ["Add", "Quantale"], "square": ["Even"], "mconv": ["Conv"], "irreducible": ["Add", "Irreducible"],
    "mlconvolution": ["LConvolution"]}
ABBREV_DICT = {
    "isCancelAdd": "IsCancelAdd", "isLeftCancelAdd": "IsLeftCancelAdd", "isRightCancelAdd": "IsRightCancelAdd",
    "cancelAdd": "AddCancel", "leftCancelAdd": "AddLeftCancel", "rightCancelAdd": "AddRightCancel",
    "cancelCommAdd": "AddCancelComm", "commAdd": "AddComm", "zero_le": "Nonneg", "zeroLE": "Nonneg",
    "zero_lt": "Pos", "zeroLT": "Pos", "lezero": "Nonpos", "le_zero": "Nonpos", "ltzero": "Neg", "lt_zero": "Neg",
    "addAntidiagonal": "Antidiagonal", "addSingle": "Single", "addSupport": "Support", "addTSupport": "TSupport",
    "addPointed": "Pointed", "addSpanning": "Spanning", "addIndicator": "Indicator", "isEven": "Even",
    "isRegular": "IsAddRegular", "isLeftRegular": "IsAddLeftRegular", "isRightRegular": "IsAddRightRegular",
    "hasUniqueRoots": "HasUniqueDiv", "hasFundamentalDomain": "HasAddFundamentalDomain",
    "quotientMeasure": "AddQuotientMeasure", "negFun": "InvFun", "uniqueProds": "UniqueSums",
    "orderOf": "AddOrderOf", "zeroLePart": "PosPart", "leZeroPart": "NegPart", "isScalarTower": "VAddAssocClass",
    "isOfFinOrder": "IsOfFinAddOrder", "isCentralScalar": "IsCentralVAdd", "function_addSemiconj": "Function_semiconj",
    "function_addCommute": "Function_commute", "divisionAddMonoid": "SubtractionMonoid",
    "subNegAddMonoid": "SubNegMonoid", "subNegZeroAddMonoid": "SubNegZeroMonoid",
    "modularCharacter": "AddModularCharacter", "addShift": "Shift", "addSubshift": "Subshift",
    "isQuotientCoveringMap": "IsAddQuotientCoveringMap", "addExact": "Exact", "isMonHom": "IsAddMonHom",
    "isPGroup": "IsAddPGroup", "mapMon": "MapAddMon", "monObj": "AddMonObj", "isModHom": "IsAddModHom",
    "mapMod": "MapAddMod", "modObj": "AddModObj", "yonedaMon": "YonedaAddMon", "conGen": "AddConGen",
    "unoneD": "unzeroD", "unone": "unzero"}
END_CAPITAL = {"LE": [""], "LT": [""], "GE": [""], "GT": [""], "WF": [""], "Coe": ["TC", "T", "HTCT"]}


def split_case(s):
    r = []
    i0 = 0
    while True:
        if i0 + 1 >= len(s):
            r.append(s)
            return r
        i1 = i0 + 1
        if s[i0] == '_' or s[i1] == '_':
            r.append(s[:i1]); s = s[i1:]; i0 = 0; continue
        if s[i1].isupper():
            strs = END_CAPITAL.get(s[:i1])
            done = False
            if strs is not None:
                for x in strs:
                    if s[i1:].startswith(x):
                        r.append(s[:i1] + x); s = s[i1 + len(x):]; i0 = 0; done = True
                        break
                if done:
                    if not s:
                        return r
                    continue
            if not s[i0].isupper():
                r.append(s[:i1]); s = s[i1:]; i0 = 0; continue
        i0 = i1


def decap_seq(s):
    out = list(s)
    for i, ch in enumerate(out):
        if ch.isupper():
            out[i] = ch.lower()
        else:
            break
    return ''.join(out)


def decap_like(r, s):
    return s if (r and r[0].isupper()) else decap_seq(s)


def apply_name_dict(parts, nd=None):
    nd = NAME_DICT if nd is None else nd
    out = []
    for x in parts:
        y = nd.get(x.lower())
        if y is not None:
            out += [decap_like(x, y[0])] + y[1:]
        else:
            out.append(x)
    return out


def fix_abbrev(l, ad=None):
    ad = ABBREV_DICT if ad is None else ad
    res = ''
    s = []
    l = list(l)
    while True:
        if not l:
            if not s:
                return res
            res += s[0]; l = s[1:]; s = []
            continue
        pre = l.pop(0)
        s = s + [pre]
        t = ''.join(s)
        if pre == '_' and t[0].isupper():
            res += s[0]; l = s[1:] + l; s = []
            continue
        post = ad.get(decap_seq(t))
        if post is not None:
            res += decap_like(t, post); s = []
        # else continue accumulating


def guess_name(s, nd=None, ad=None):
    # mapTokens '\'' : áp dụng cho từng đoạn tách bởi '
    return "'".join(fix_abbrev(apply_name_dict(split_case(tok), nd), ad) if tok else tok for tok in s.split("'"))


def load_dicts(lean_file):
    """Đọc nameDict và abbreviationDict trực tiếp từ mã nguồn Translate/*.lean."""
    txt = open(lean_file, encoding='utf-8').read()
    nd, ad = {}, {}
    m = re.search(r'def nameDict[^\[]*\[(.*?)\]\s*\n\n', txt, re.S)
    if m:
        for k, v in re.findall(r'\("([^"]+)",\s*\[([^\]]*)\]\)', m.group(1)):
            nd[k] = re.findall(r'"([^"]*)"', v)
    m = re.search(r'def abbreviationDict[^\[]*\[(.*?)\]\s*\n\n', txt, re.S)
    if m:
        for k, v in re.findall(r'\("([^"]+)",\s*"([^"]*)"\)', m.group(1)):
            ad[k] = v
    return nd, ad
