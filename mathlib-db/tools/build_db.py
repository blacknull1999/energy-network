"""Dựng cơ sở dữ liệu Mathlib từ mã nguồn (không biên dịch).
Dùng: python3 -I build_db.py <thư mục mathlib4> <thư mục đầu ra>"""
import sys, os, re, json, sqlite3, time, subprocess, array, hashlib
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_scan as L

ROOT = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
HF = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
DB = os.path.join(OUT, 'mathlib.db')

SHORT_VAR = re.compile(r"^[A-Za-zα-ωΑ-Ω𝕜][₀-₉0-9'ᵢⱼ]*$")


def parse_one(rel):
    path = os.path.join(ROOT, rel)
    text = open(path, encoding='utf-8').read()
    r = L.parse_file(text)
    r.pop('masked')
    r['rel'] = rel
    r['n_lines'] = text.count('\n') + 1
    return r


def conclusion(sig):
    """phần sau dấu ':' đầu tiên ở độ sâu 0 (bỏ binder)."""
    depth = 0
    for i, c in enumerate(sig):
        if c in '([{⟨⦃⟪':
            depth += 1
        elif c in ')]}⟩⦄⟫':
            depth = max(0, depth - 1)
        elif c == ':' and depth == 0 and not sig.startswith(':=', i) and not sig.startswith('::', i) \
                and (i == 0 or sig[i - 1] != ':'):
            return sig[i + 1:]
    return ''


def shape_of(stmt):
    concl = L.norm_ws(conclusion(stmt))
    def rep(m):
        w = m.group(1)
        return '□' if SHORT_VAR.match(w) else w
    return L.IDENT_RE.sub(lambda m: rep(m), concl)


def camel_words(name):
    ws = set()
    for comp in re.split(r'[._]', name):
        if not comp:
            continue
        ws.add(comp)
        for p in re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9₀-₉\']+|[A-Z]+|[^\W\d_]+', comp):
            ws.add(p)
    return ' '.join(sorted(ws))


def main():
    t0 = time.time()
    commit = subprocess.run(['git', '-C', ROOT, 'log', '-1', '--format=%H|%cI'], capture_output=True, text=True).stdout.strip()
    toolchain = open(os.path.join(ROOT, 'lean-toolchain')).read().strip()
    files = []
    for dp, dn, fn in os.walk(os.path.join(ROOT, 'Mathlib')):
        for f in fn:
            if f.endswith('.lean'):
                files.append(os.path.relpath(os.path.join(dp, f), ROOT))
    files.sort()
    if os.path.exists(os.path.join(ROOT, 'Mathlib.lean')):
        files.insert(0, 'Mathlib.lean')
    print('files', len(files), flush=True)
    with Pool(os.cpu_count()) as pool:
        results = pool.map(parse_one, files, chunksize=20)
    print('parsed %.1fs' % (time.time() - t0), flush=True)

    add_nd, add_ad = L.load_dicts(os.path.join(ROOT, 'Mathlib/Tactic/Translate/ToAdditive.lean'))
    dual_nd, dual_ad = L.load_dicts(os.path.join(ROOT, 'Mathlib/Tactic/Translate/ToDual.lean'))

    # ---------- danh sách khai báo ----------
    rows = []          # dict cho mỗi khai báo
    ctx_ids = {}
    modules = []
    translations = {'to_additive': {}, 'to_dual': {}}
    pending_attr = []  # (attr text, target names, ns, opens)
    for mi, r in enumerate(results):
        mod = r['rel'][:-5].replace('/', '.')
        modules.append(dict(id=mi, name=mod, path=r['rel'], doc=r['module_doc'], n_lines=r['n_lines'],
                            imports=r['imports']))
        for d in r['decls']:
            if d['kind'] == '@translation':
                translations['to_additive'][d['src']] = d['tgt']
                continue
            if d['kind'] == '@attribute':
                pending_attr.append((d['attrs'][0], d['targets'], d['ns'], d['opens'], mi))
                continue
            nm = d.get('name')
            ns = d['ns']
            if nm is None:
                full = 'inst@%s:%d' % (mod, d['line'])
                auto = 1
            else:
                auto = 0
                if nm.startswith('_root_.'):
                    full = nm[7:]
                else:
                    full = '.'.join(ns + [nm]) if ns else nm
            full = full.replace('«', '').replace('»', '')
            ctx_key = (tuple(d['opens']), tuple(d['vars']))
            cid = ctx_ids.setdefault(ctx_key, len(ctx_ids))
            attrs_txt = ' ; '.join(L.norm_ws(a) for a in d['attrs'])
            row = dict(name=full, kind=d['kind'], module=mi, line=d['line'], end_line=d['end_line'],
                       statement=d['statement'], doc=d['doc'], attrs=attrs_txt, ns='.'.join(ns), ctx=cid,
                       private=int('private' in d['mods']), protected=int('protected' in d['mods']),
                       noncomputable=int('noncomputable' in d['mods']), auto=auto,
                       deprecated=int('deprecated' in attrs_txt), simp=int(bool(re.search(r'\bsimp\b', attrs_txt))),
                       origin='source', origin_idx=None, src=d['src'], sig=d['sig'], body=d['body'],
                       opens=d['opens'], nsl=ns, target=d.get('target'), target_suffix=d.get('target_suffix'))
            idx = len(rows)
            rows.append(row)
            row['attr_docs'] = d.get('attr_docs') or {}
            for ck, cn, cs, cdoc in d.get('children', []) or []:
                rows.append(dict(name=full + '.' + cn.replace('«', '').replace('»', ''), kind=ck, module=mi,
                                 line=d['line'], end_line=d['end_line'], statement=cs, doc=cdoc, attrs='',
                                 ns=full, ctx=cid, private=0, protected=0, noncomputable=0, auto=0, deprecated=0,
                                 simp=0, origin=ck, origin_idx=idx, src=None, sig=cs, body='', opens=d['opens'],
                                 nsl=full.split('.'), target=None, target_suffix=None))

    name_idx = {}
    priv_idx = {}
    for i, r in enumerate(rows):
        if r['private']:
            priv_idx.setdefault((r['module'], r['name']), i)
        else:
            name_idx.setdefault(r['name'], i)
    for i, r in enumerate(rows):
        if r['private']:
            name_idx.setdefault(r['name'], i) if False else None
    CUR = {'mod': None}

    def lookup(c):
        if CUR['mod'] is not None:
            j = priv_idx.get((CUR['mod'], c))
            if j is not None:
                return j
        return name_idx.get(c)

    def resolve(tok, nsl, opens):
        if tok.startswith('_root_.'):
            return lookup(tok[7:])
        for k in range(len(nsl), -1, -1):
            c = '.'.join(nsl[:k] + [tok]) if k else tok
            j = lookup(c)
            if j is not None:
                return j
            for o in opens:
                c = ('.'.join(nsl[:k]) + '.' if k else '') + o + '.' + tok
                j = lookup(c)
                if j is not None:
                    return j
        return None

    def resolve_ref(tok, nsl, opens):
        tok = tok.lstrip('@').replace('«', '').replace('»', '')
        parts = tok.split('.')
        for drop in range(0, min(3, len(parts))):
            t = '.'.join(parts[:len(parts) - drop])
            if not t:
                break
            j = resolve(t, nsl, opens)
            if j is not None:
                return j
        return None

    # ---------- to_additive / to_dual sinh tự động ----------
    def attr_spec(attr, which):
        """Trả về (có thuộc tính, tên tường minh hoặc None, self/existing)."""
        for part in attr.split(' ; ') if ' ; ' in attr else [attr]:
            pass
        m = re.search(r'(?<![\w.])' + which + r'\??\b(.*)', attr, re.S)
        if not m:
            return None
        rest = m.group(1)
        # cắt tới dấu phẩy ở độ sâu 0 (thuộc tính tiếp theo)
        depth, cut = 0, len(rest)
        for i, c in enumerate(rest):
            if c in '([':
                depth += 1
            elif c in ')]':
                depth -= 1
            elif c == ',' and depth == 0:
                cut = i; break
        rest = rest[:cut]
        rest = re.sub(r'\((?:[^()]|\([^()]*\))*\)', ' ', rest)
        toks = rest.split()
        flags = set()
        name = None
        for t in toks:
            if t in ('self', 'existing'):
                flags.add(t)
            elif t == '?':
                continue
            elif re.match(L.ATOM, t):
                name = t
                break
        return name, flags

    def translate_prefix(parts, which):
        tr = translations[which]
        for k in range(len(parts), 0, -1):
            p = '.'.join(parts[:k])
            if p in tr:
                return tr[p].split('.') + parts[k:]
        return parts

    def swap_tokens(st, pairs):
        out = []
        i = 0
        keys = sorted(pairs, key=len, reverse=True)
        while i < len(st):
            for k in keys:
                if st.startswith(k, i):
                    out.append(pairs[k]); i += len(k); break
            else:
                out.append(st[i]); i += 1
        return ''.join(out)

    def fix_inv(st):
        # a⁻¹ -> -a ; (x)⁻¹ -> -(x)
        while '⁻¹' in st:
            p = st.index('⁻¹')
            j = p
            if j > 0 and st[j - 1] == ')':
                depth = 0; j -= 1
                while j >= 0:
                    if st[j] == ')': depth += 1
                    elif st[j] == '(':
                        depth -= 1
                        if depth == 0: break
                    j -= 1
                j = max(j, 0)
            else:
                while j > 0 and re.match(r"[\w'.₀-₉]", st[j - 1]):
                    j -= 1
            st = st[:j] + '-' + st[j:p] + st[p + 2:]
        return st

    def translate_stmt(r, which):
        st = r['statement'] or ''
        if not st:
            return ''
        tr = translations[which]
        def rep(m):
            tok = m.group(1)
            if tok.startswith('@'):
                pre, tok = '@', tok[1:]
            else:
                pre = ''
            j = resolve_ref(tok, r['nsl'], r['opens'])
            if j is not None and rows[j]['name'] in tr and rows[j]['name'].endswith(tok.split('.')[-1]):
                newn = tr[rows[j]['name']].split('.')
                return pre + '.'.join(newn[-len(tok.split('.')):])
            return m.group(0)
        st = L.IDENT_RE.sub(rep, st)
        if which == 'to_additive':
            st = swap_tokens(st, {'Type*': 'Type*', 'Sort*': 'Sort*', '|ₘ': '|', '∏': '∑', '*': '+', '/': '-', '•': '+ᵥ', '⁻¹': '⁻¹'})
            st = fix_inv(st)
            st = re.sub(r'(?<![\w.₀-₉])1(?![\w.₀-₉])', '0', st)
            st = re.sub(r"(?<![\w'.])([\w'.₀-₉]+|\([^()]*\)) \^ ([\w'.₀-₉]+|\([^()]*\))(?![\w'.])", r'\2 • \1', st)
        else:
            st = swap_tokens(st, {'≤': '≥', '<': '>', '≥': '≤', '>': '<', '⊔': '⊓', '⊓': '⊔', '⊤': '⊥', '⊥': '⊤',
                                  '⨆': '⨅', '⨅': '⨆', '->': '->', '<|': '<|', '|>': '|>', '<$>': '<$>', '=>': '=>', '<;>': '<;>', '←': '←'})
        return st

    gen_count = {'to_additive': 0, 'to_dual': 0}
    for which, nd, ad in (('to_additive', add_nd, add_ad), ('to_dual', dual_nd, dual_ad)):
        # lần 1: ghi lại ánh xạ tên cho các khai báo có tên tường minh hoặc đoán
        targets = []
        for i, r in enumerate(list(rows)):
            if r['origin'] != 'source' or which not in r['attrs']:
                continue
            spec = attr_spec(r['attrs'], which)
            if spec is None:
                continue
            nm, flags = spec
            if 'self' in flags:
                continue
            parts = r['name'].split('.')
            if nm and '.' in nm:
                tgt = nm
            else:
                pre = translate_prefix(parts[:-1], which)
                last = nm if nm else L.guess_name(parts[-1], nd, ad)
                tgt = '.'.join(pre + [last])
            if tgt == r['name']:
                continue
            translations[which][r['name']] = tgt
            if 'existing' not in flags:
                targets.append((i, tgt))
        for attr, tnames, ns, opens, mi in pending_attr:
            if which not in attr:
                continue
            spec = attr_spec(attr, which)
            if spec is None:
                continue
            nm, flags = spec
            for tn in tnames:
                j = resolve_ref(tn, ns, opens)
                if j is None:
                    continue
                parts = rows[j]['name'].split('.')
                if nm and '.' in nm:
                    tgt = nm
                elif nm:
                    tgt = '.'.join(translate_prefix(parts[:-1], which) + [nm])
                else:
                    tgt = '.'.join(translate_prefix(parts[:-1], which) + [L.guess_name(parts[-1], nd, ad)])
                translations[which][rows[j]['name']] = tgt
                if 'existing' not in flags and tgt not in name_idx:
                    targets.append((j, tgt))
        for i, tgt in targets:
            if tgt in name_idx:
                continue
            r = rows[i]
            g = dict(r)
            g.update(name=tgt, origin=which, origin_idx=i, statement=translate_stmt(r, which), src=None, sig='',
                     doc=(r.get('attr_docs') or {}).get(which), body='', attrs='', simp=r['simp'])
            name_idx[tgt] = len(rows)
            rows.append(g)
            gen_count[which] += 1
            # trường/constructor của structure cũng được dịch
    print('rows', len(rows), gen_count, '%.1fs' % (time.time() - t0), flush=True)

    # bí danh (alias) mang phát biểu của đích
    for r in rows:
        if r['kind'] == 'alias' and r.get('target') and not r['statement']:
            CUR0 = None
            j = resolve_ref(r['target'], r['nsl'], r['opens'])
            if j is not None and rows[j]['statement']:
                st = rows[j]['statement']
                if r.get('target_suffix') and '↔' in st:
                    b, c = st.rsplit(':', 1) if ':' in st else ('', st)
                    if '↔' in c:
                        lhs, rhs = c.split('↔', 1)
                        st = (b + ': ' if b else ': ') + (lhs.strip() + ' → ' + rhs.strip() if r['target_suffix'] == 'mp' else rhs.strip() + ' → ' + lhs.strip())
                r['statement'] = st
                r['sig'] = st
    # ---------- phụ thuộc ----------
    ctx_vars = {cid: '\n'.join(k[1]) for k, cid in ctx_ids.items()}
    BINDER_RE = re.compile(r'[({⦃\[⟨]\s*((?:' + L.ATOM + r'\s+)*' + L.ATOM + r')\s*:(?!=)')
    KW_RE = re.compile(r'(?:\bfun|∀|∃|∃!|λ|\bintro|\brintro|\bintros|\bobtain|\brcases|\bcases|\binduction|'
                       r'\bwith|\blet|\bhave|\bset|\bgeneralizing|\bchoose|\bfilter_upwards|\bext|\bfunext|\bintro\b|'
                       r'\brefine\s*⟨|\bsuffices|\bcalc|\brenaming|\bnext|\bcase|\|)\s+([^,:=↦⊢\n]*)')
    PAT_RE = re.compile(r'⟨([^⟩]*)⟩')

    def local_names(txt):
        out = set()
        for m in BINDER_RE.finditer(txt):
            out.update(m.group(1).split())
        for m in KW_RE.finditer(txt):
            for w in re.findall(L.ATOM, m.group(1)):
                out.add(w)
        for m in PAT_RE.finditer(txt):
            for w in re.findall(L.ATOM, m.group(1)):
                if SHORT_VAR.match(w) or w.startswith('h'):
                    out.add(w)
        return out

    edges = {}
    nsrc = 0
    for i, r in enumerate(rows):
        if r['origin'] in ('to_additive', 'to_dual'):
            continue
        if r['origin'] in ('field', 'constructor'):
            if r['origin_idx'] is not None:
                edges[(i, r['origin_idx'])] = 1
            continue
        nsrc += 1
        nsl, opens = r['nsl'], r['opens']
        CUR['mod'] = r['module']
        locals_ = local_names(r['sig'] + '\n' + ctx_vars[r['ctx']] + '\n' + r['body'])
        seen = {}
        if r['kind'] == 'alias' and r['target']:
            j = resolve_ref(r['target'], nsl, opens)
            if j is not None and j != i:
                seen[j] = 1
        for part, flag in ((r['sig'], 1), (r['body'], 0)):
            if not part:
                continue
            for m in L.IDENT_RE.finditer(part):
                tok = m.group(1)
                if tok[0] in L.LAMBDA_LIKE:
                    continue
                if tok.lstrip('@').split('.')[0] in locals_:
                    continue
                j = resolve_ref(tok, nsl, opens)
                if j is None or j == i:
                    continue
                if seen.get(j, 0) < flag or j not in seen:
                    seen[j] = max(seen.get(j, 0), flag)
        for j, f in seen.items():
            edges[(i, j)] = f
    # khai báo sinh tự động: dịch phụ thuộc của bản gốc
    needs_of = {}
    for (a, b), f in edges.items():
        needs_of.setdefault(a, []).append((b, f))
    for i, r in enumerate(rows):
        if r['origin'] not in ('to_additive', 'to_dual'):
            continue
        tr = translations[r['origin']]
        for b, f in needs_of.get(r['origin_idx'], []):
            nb = name_idx.get(tr.get(rows[b]['name'], ''), b)
            if nb != i:
                edges[(i, nb)] = f
    print('edges', len(edges), '%.1fs' % (time.time() - t0), flush=True)

    # ---------- ghép dữ liệu chính xác từ MathlibGraph (Hugging Face) ----------
    hf_edges = {}
    hf_info = {}
    if HF and os.path.isdir(HF):
        import csv, gzip
        csv.field_size_limit(10 ** 8)
        modid0 = {m['name']: m['id'] for m in modules}
        hf_kind = {}
        for r in csv.DictReader(open(os.path.join(HF, 'v2/declaration/metrics.csv'), encoding='utf-8')):
            hf_kind[r['name']] = (r['kind'], r.get('file_module') or '')
        full_idx = dict(name_idx)
        for (mod, nm), j in priv_idx.items():
            full_idx.setdefault(nm, j)
        added = 0
        for nm, (k, fm) in hf_kind.items():
            if nm in full_idx or '_private' in nm:
                continue
            rows.append(dict(name=nm, kind=k, module=modid0.get(fm), line=None, end_line=None, statement='',
                             doc=None, attrs='', ns='.'.join(nm.split('.')[:-1]), ctx=None, private=0, protected=0,
                             noncomputable=0, auto=0, deprecated=0, simp=0, origin='hf', origin_idx=None, src=None,
                             sig='', body='', opens=[], nsl=[], target=None, target_suffix=None, ext_module=fm))
            full_idx[nm] = len(rows) - 1
            added += 1
        n_e = n_keep = 0
        with gzip.open(os.path.join(HF, 'mathlib_edges.csv.gz'), 'rt', encoding='utf-8') as f:
            rd = csv.reader(f)
            next(rd)
            for row in rd:
                n_e += 1
                a = full_idx.get(row[0]); b = full_idx.get(row[1])
                if a is None or b is None or a == b:
                    continue
                hf_edges[(a, b)] = 1 if row[2] == 'True' else 0
        hf_info = dict(hf_nodes=len(hf_kind), hf_nodes_added=added, hf_edges=n_e, hf_edges_kept=len(hf_edges),
                       hf_commit='534cf0b (2026-02-02)')
        print('hf', hf_info, '%.1fs' % (time.time() - t0), flush=True)

    # ---------- ghi SQLite ----------
    if os.path.exists(DB):
        os.remove(DB)
    con = sqlite3.connect(DB)
    con.executescript('''
    PRAGMA page_size=8192; PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
    CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE modules(id INTEGER PRIMARY KEY, name TEXT UNIQUE, path TEXT, doc TEXT, n_lines INT, n_decls INT);
    CREATE TABLE imports(src INT, dst INT, public INT, PRIMARY KEY(src,dst)) WITHOUT ROWID;
    CREATE TABLE contexts(id INTEGER PRIMARY KEY, opens TEXT, variables TEXT);
    CREATE TABLE decls(id INTEGER PRIMARY KEY, name TEXT NOT NULL, short TEXT, kind TEXT, module_id INT,
      line INT, end_line INT, statement TEXT, shape TEXT, docstring TEXT, attrs TEXT, namespace TEXT,
      context_id INT, private INT, protected INT, noncomputable INT, deprecated INT, simp INT,
      auto_name INT, origin TEXT, origin_id INT, name_words TEXT, n_uses INT DEFAULT 0, n_needs INT DEFAULT 0, ext_module TEXT);
    CREATE TABLE sources(id INTEGER PRIMARY KEY, src TEXT);
    CREATE TABLE deps(src INT, dst INT, in_type INT, how INT, PRIMARY KEY(src,dst)) WITHOUT ROWID;
    ''')
    con.executemany('INSERT INTO meta VALUES(?,?)', [
        ('mathlib_commit', commit.split('|')[0]), ('mathlib_commit_date', commit.split('|')[1] if '|' in commit else ''),
        ('lean_toolchain', toolchain), ('built_at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
        ('source', 'github.com/leanprover-community/mathlib4 (mã nguồn, quét tĩnh, không biên dịch)'),
        ('deps_note', 'deps.how: 1 = suy từ mã nguồn (quét tĩnh), 2 = chính xác từ MathlibGraph, 3 = cả hai'),
        ('hf', json.dumps(hf_info))])
    ndecl = {}
    for r in rows:
        ndecl[r['module']] = ndecl.get(r['module'], 0) + 1
    con.executemany('INSERT INTO modules VALUES(?,?,?,?,?,?)',
                    [(m['id'], m['name'], m['path'], m['doc'], m['n_lines'], ndecl.get(m['id'], 0)) for m in modules])
    modid = {m['name']: m['id'] for m in modules}
    imp = set()
    for m in modules:
        for nm, pub in m['imports']:
            if nm in modid:
                imp.add((m['id'], modid[nm], int(pub)))
    con.executemany('INSERT OR IGNORE INTO imports VALUES(?,?,?)', sorted(imp))
    con.executemany('INSERT INTO contexts VALUES(?,?,?)',
                    [(cid, ' '.join(k[0]), '\n'.join(k[1])) for k, cid in ctx_ids.items()])
    all_edges = {}
    for k, f in edges.items():
        all_edges[k] = (f, 1)
    for k, ex in hf_edges.items():
        if k in all_edges:
            all_edges[k] = (all_edges[k][0], 3)
        else:
            all_edges[k] = (None, 2)
    uses = [0] * len(rows); needs = [0] * len(rows)
    for (a, b) in all_edges:
        needs[a] += 1; uses[b] += 1

    def gen():
        for i, r in enumerate(rows):
            st = r['statement'] or ''
            yield (i + 1, r['name'], r['name'].rsplit('.', 1)[-1], r['kind'], r['module'], r['line'], r['end_line'],
                   st or None, shape_of(st) if st else None, r['doc'], r['attrs'] or None, r['ns'] or None, r['ctx'],
                   r['private'], r['protected'], r['noncomputable'], r['deprecated'], r['simp'], r['auto'],
                   r['origin'], None if r['origin_idx'] is None else r['origin_idx'] + 1,
                   camel_words(r['name']), uses[i], needs[i], r.get('ext_module'))
    con.executemany('INSERT INTO decls VALUES(' + ','.join('?' * 25) + ')', gen())
    con.executemany('INSERT INTO sources VALUES(?,?)', ((i + 1, r['src']) for i, r in enumerate(rows) if r['src']))
    con.executemany('INSERT INTO deps VALUES(?,?,?,?)', sorted((a + 1, b + 1, f, h) for (a, b), (f, h) in all_edges.items()))
    print('inserted %.1fs' % (time.time() - t0), flush=True)
    con.executescript('''
    CREATE INDEX decls_name ON decls(name);
    CREATE INDEX decls_name_nc ON decls(name COLLATE NOCASE);
    CREATE INDEX decls_short ON decls(short COLLATE NOCASE);
    CREATE INDEX decls_module ON decls(module_id, line);
    CREATE INDEX decls_shape ON decls(shape);
    CREATE INDEX deps_rev ON deps(dst, src);
    CREATE INDEX imports_rev ON imports(dst, src);
    CREATE VIRTUAL TABLE fts USING fts5(name_words, statement, docstring, content='decls', content_rowid='id',
        tokenize="unicode61 remove_diacritics 2");
    INSERT INTO fts(rowid, name_words, statement, docstring) SELECT id, name_words, statement, docstring FROM decls;
    CREATE VIRTUAL TABLE tri USING fts5(statement, shape, content='decls', content_rowid='id', tokenize='trigram');
    INSERT INTO tri(rowid, statement, shape) SELECT id, statement, shape FROM decls WHERE statement IS NOT NULL;
    INSERT INTO fts(fts) VALUES('optimize'); INSERT INTO tri(tri) VALUES('optimize');
    ANALYZE;
    ''')
    con.commit()
    con.execute('VACUUM')
    con.close()
    print('indexed %.1fs' % (time.time() - t0), flush=True)

    # ---------- mảng kề CSR (mmap) ----------
    n = len(rows) + 1
    def csr(pairs, fname):
        off = array.array('I', [0]) * (n + 1)
        for a, _ in pairs:
            off[a + 1] += 1
        for k in range(n):
            off[k + 1] += off[k]
        tgt = array.array('I', [0]) * len(pairs)
        pos = array.array('I', off[:-1])
        for a, b in pairs:
            tgt[pos[a]] = b; pos[a] += 1
        with open(os.path.join(OUT, fname), 'wb') as f:
            f.write(b'MLCSR1\0\0')
            f.write(array.array('Q', [n, len(pairs)]).tobytes())
            off.tofile(f); tgt.tofile(f)
    fwd = sorted((a + 1, b + 1) for (a, b) in all_edges)
    csr(fwd, 'deps_needs.csr')
    csr(sorted((b, a) for a, b in fwd), 'deps_uses.csr')
    with open(os.path.join(OUT, 'build_stats.json'), 'w') as f:
        kinds = {}
        for r in rows:
            k = r['kind'] if r['origin'] == 'source' else r['origin'] if r['origin'] in ('to_additive', 'to_dual') else r['kind']
            kinds[k] = kinds.get(k, 0) + 1
        json.dump(dict(commit=commit, toolchain=toolchain, files=len(files), decls=len(rows), source_decls=nsrc,
                       edges=len(all_edges), static_edges=len(edges), hf=hf_info, generated=gen_count, kinds=kinds, seconds=round(time.time() - t0, 1)),
                  f, ensure_ascii=False, indent=1)
    print('done %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
