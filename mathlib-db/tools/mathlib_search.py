#!/usr/bin/env python3
"""Tra cứu Mathlib offline. Cần Python 3.9+, lmdb, tantivy (numpy + model2vec/fastembed cho ngôn ngữ tự nhiên).

  python3 mathlib_search.py name add_comm
  python3 mathlib_search.py text "continuous image compact"
  python3 mathlib_search.py stmt "∑ i ∈ Finset.range * , * = *"
  python3 mathlib_search.py struct "a + b = b + a"            # dạng chuẩn / cấu trúc
  python3 mathlib_search.py ask "the square root of 2 is irrational"
  python3 mathlib_search.py uses Finset.sum_comm      # ai dùng X
  python3 mathlib_search.py needs Finset.sum_comm     # X cần gì
  python3 mathlib_search.py tree Finset.sum_comm --depth 2
  python3 mathlib_search.py show Finset.sum_comm      # đầy đủ: phát biểu, docstring, mã nguồn, ngữ cảnh
  python3 mathlib_search.py serve --port 8765         # trang web cục bộ
  python3 mathlib_search.py bench
Thêm --json để lấy kết quả dạng JSON (dùng cho chương trình khác).
"""
import sys, os, re, json, mmap, time, argparse, struct, math

try:
    import lmdb  # lớp khoá-giá trị nhanh (tùy chọn)
except ImportError:
    lmdb = None
try:
    import tantivy  # toàn văn Rust (tùy chọn)
except ImportError:
    tantivy = None
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # truy vấn nhỏ: 1 luồng nhanh hơn nhiều luồng
os.environ.setdefault('OMP_NUM_THREADS', '1')
try:
    import numpy as np  # vector ngôn ngữ tự nhiên (tùy chọn)
except ImportError:
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
SHORT_VAR = re.compile(r"^[A-Za-zα-ωΑ-Ω𝕜][₀-₉0-9'ᵢⱼ]*$")
_IDSTART = r"[^\W\d]|[℀-⅏]"
_IDREST = r"[\w'!?℀-⅏₀-₉ₐ-ₜᵢ-ᵪⱼ]"
ATOM = rf"(?:«[^»]*»|(?:{_IDSTART}){_IDREST}*)"
IDENT_RE = re.compile(rf"(?<![\w'.℀-⅏₀-₉])@?({ATOM}(?:\.{ATOM})*)")
COLS = 'id,name,kind,origin,module_id,line,statement,docstring,n_uses,n_needs'


def norm_ws(s):
    return re.sub(r'\s+', ' ', s).strip()


def shape_of_concl(concl):
    concl = norm_ws(concl)
    return IDENT_RE.sub(lambda m: '□' if SHORT_VAR.match(m.group(1)) else m.group(1), concl)


class CSR:
    """Mảng kề nén (CSR) đọc bằng mmap: offsets[n+1], targets[m] kiểu uint32."""
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr = self.mm[:24]
        assert hdr[:6] == b'MLCSR1'
        self.n, self.m = memoryview(hdr[8:24]).cast('Q')
        mv = memoryview(self.mm)
        self.off = mv[24:24 + 4 * (self.n + 1)].cast('I')
        self.tgt = mv[24 + 4 * (self.n + 1):24 + 4 * (self.n + 1) + 4 * self.m].cast('I')

    def __getitem__(self, i):
        return self.tgt[self.off[i]:self.off[i + 1]]

    def degree(self, i):
        return self.off[i + 1] - self.off[i]

    def closure(self, start, depth=None, limit=None):
        seen = {start: 0}
        frontier = [start]
        d = 0
        while frontier and (depth is None or d < depth):
            d += 1
            nxt = []
            for u in frontier:
                for v in self.tgt[self.off[u]:self.off[u + 1]]:
                    if v not in seen:
                        seen[v] = d
                        nxt.append(v)
                        if limit and len(seen) > limit:
                            return seen
            frontier = nxt
        return seen


class MathlibDB:
    """Truy xuất Mathlib. Lớp nhanh: LMDB (bản ghi, tên, cấu trúc), Tantivy (từ khoá, ký hiệu, ngôn ngữ
    tự nhiên), mảng kề mmap (phụ thuộc), numpy (vector). Không cần SQLite khi chạy."""

    def __init__(self, folder=HERE, hot=False):
        self.folder = folder
        fast = os.path.join(folder, 'fast')
        if lmdb is None or tantivy is None:
            raise SystemExit('Cần cài lmdb và tantivy (xem requirements.txt / thư mục wheels).')
        self.needs_g = CSR(os.path.join(folder, 'deps_needs.csr'))
        self.uses_g = CSR(os.path.join(folder, 'deps_uses.csr'))
        self.kv_env = lmdb.open(os.path.join(fast, 'kv.lmdb'), readonly=True, lock=False, max_dbs=8, readahead=False)
        self.kv_name = self.kv_env.open_db(b'name', create=False)
        self.kv_rec = self.kv_env.open_db(b'rec', create=False)
        self.kv_full = self.kv_env.open_db(b'full', create=False)
        self.kv_ctx = self.kv_env.open_db(b'ctx', create=False)
        self.kv_short = self.kv_env.open_db(b'short', create=False, dupsort=True, dupfixed=True)
        self.kv_meta = self.kv_env.open_db(b'meta', create=False)
        self.kv = self.kv_env.begin(buffers=False)
        self._meta = json.loads(self.kv.get(b'meta', db=self.kv_meta))
        self.modules = {int(k): v for k, v in self._meta.pop('modules').items()}
        self.tv_code = tantivy.Index.open(os.path.join(fast, 'tantivy_code')); self.tv_code_s = self.tv_code.searcher()
        self.tv_nl = tantivy.Index.open(os.path.join(fast, 'tantivy_nl')); self.tv_nl_s = self.tv_nl.searcher()
        self.tv_st = tantivy.Index.open(os.path.join(fast, 'tantivy_stmt'))
        self.tv_st.register_tokenizer('tri', tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.ngram(3, 3, False)).build())
        self.tv_st_s = self.tv_st.searcher()
        sys.path.insert(0, HERE)
        import lean_struct
        self.S = lean_struct
        sp = os.path.join(fast, 'struct.lmdb')
        self.st_env = lmdb.open(sp, readonly=True, lock=False, max_dbs=4, readahead=False)
        self.st_tree = self.st_env.open_db(b'tree', create=False)
        self.st_key = self.st_env.open_db(b'key', create=False, dupsort=True, dupfixed=True)
        self.st = self.st_env.begin(buffers=True)
        self.st_cur = self.st.cursor(db=self.st_key)
        self._nl = None
        self._name_idx = None
        if hot:
            self.name_index()

    def engines(self):
        return dict(lmdb=True, tantivy=True, mmap_csr=True, numpy=np is not None,
                    vectors=[m for m in ('bge', 'm2v') if os.path.exists(os.path.join(self.folder, 'nl_vec_%s.npy' % m))])

    def meta(self):
        return dict(self._meta)

    def name_index(self):
        """chỉ mục nóng trong RAM (tuỳ chọn): tên -> id, tra 0,5 µs."""
        if self._name_idx is None:
            d = {}
            with self.kv_env.begin() as tx:
                for k, v in tx.cursor(db=self.kv_name):
                    d[k.decode()] = struct.unpack('>I', v)[0]
            self._name_idx = d
        return self._name_idx

    def id_of(self, name):
        if self._name_idx is not None:
            return self._name_idx.get(name)
        k = name.encode()
        if not k or len(k) >= 500:
            return None
        v = self.kv.get(k, db=self.kv_name)
        return struct.unpack('>I', v)[0] if v else None

    def get(self, name_or_id):
        i = name_or_id if isinstance(name_or_id, int) else self.id_of(name_or_id)
        if i is None:
            return None
        v = self.kv.get(struct.pack('>I', i), db=self.kv_rec)
        return json.loads(v) if v else None

    def show(self, name):
        """bản ghi đầy đủ: phát biểu, docstring, mã nguồn (cả chứng minh), open/variable đang hiệu lực."""
        r = self.get(name)
        if r is None:
            c = self.name(name, 1)
            if not c:
                return None
            r = c[0]
        f = json.loads(self.kv.get(struct.pack('>I', r['id']), db=self.kv_full) or b'{}')
        r.update(f)
        if f.get('context_id') is not None:
            c = self.kv.get(struct.pack('>I', f['context_id']), db=self.kv_ctx)
            if c:
                r['opens'], r['variables'] = json.loads(c)
        if f.get('origin_id'):
            o = self.get(f['origin_id'])
            r['origin_name'] = o['name'] if o else None
        return r

    # ---- tìm theo tên: chính xác -> tiền tố (con trỏ LMDB) -> tên ngắn -> từ trong tên ----
    def name(self, q, limit=30):
        q = q.strip()
        res, seen = [], set()
        def add(r):
            if r and r['id'] not in seen:
                seen.add(r['id']); res.append(r)
        add(self.get(q))
        cur = self.kv.cursor(db=self.kv_name)
        pre = []
        if q and len(q.encode()) < 500 and cur.set_range(q.encode()):
            for k, v in cur:
                if not k.startswith(q.encode()) or len(pre) >= 60:
                    break
                pre.append(struct.unpack('>I', v)[0])
        pre_r = [self.get(i) for i in pre]
        for r in sorted((r for r in pre_r if r), key=lambda r: -r['n_uses'])[:limit]:
            add(r)
        if len(res) < limit:
            short = q.rsplit('.', 1)[-1].lower()
            c = self.kv.cursor(db=self.kv_short)
            if short and len(short.encode()) < 500 and c.set_key(short.encode()):
                for v in c.iternext_dup():
                    r = self.get(struct.unpack('>II', v)[1])
                    if r and (q.lower() == short or r['name'].lower().endswith(q.lower())):
                        add(r)
                    if len(res) >= limit:
                        break
        if len(res) < limit:
            for r in self.text(q.replace('.', ' ').replace('_', ' '), limit, fields=['name_words']):
                add(r)
        return res[:limit]

    # ---- từ khoá (BM25, Tantivy): tên + phát biểu + docstring ----
    def text(self, q, limit=30, fields=None):
        toks = [t.replace("'", '') for t in re.findall(r"[\w']+", q)]
        toks = [t for t in toks if t]
        if not toks:
            return []
        fields = fields or ['name_words', 'statement', 'docstring']
        qq = self.tv_code.parse_query(' AND '.join(toks), fields,
                                      field_boosts={'name_words': 10.0, 'statement': 2.0, 'docstring': 1.0})
        hits = self.tv_code_s.search(qq, limit * 3).hits
        res = []
        for s_, a in hits:
            r = self.get(self.tv_code_s.doc(a)['id'][0])
            if r:
                r['_s'] = s_ + 0.15 * math.log1p(r['n_uses'])
                res.append(r)
        res.sort(key=lambda r: -r.pop('_s'))
        return res[:limit]

    # ---- chuỗi ký hiệu trong phát biểu ('*' = bất kỳ), chỉ mục 3-gram Tantivy ----
    def stmt(self, pattern, limit=30):
        pattern = norm_ws(pattern)
        frags = [f.strip() for f in pattern.split('*') if f.strip()]
        rx = re.compile('.*?'.join(re.escape(f).replace('\\ ', '\\s*') for f in frags), re.S)
        grams = set()
        for f in frags:
            grams.update(f[j:j + 3] for j in range(len(f) - 2))
        if not grams:
            return []
        Q = tantivy.Query
        q = Q.boolean_query([(tantivy.Occur.Must, Q.term_query(self.tv_st.schema, 'st', g)) for g in grams])
        out = []
        for _, a in self.tv_st_s.search(q, 3000, order_by_field='pop').hits:
            r = self.get(self.tv_st_s.doc(a)['id'][0])
            if r and r['statement'] and rx.search(r['statement']):
                out.append(r)
                if len(out) >= limit:
                    break
        return out

    # ---- tìm theo cấu trúc (cây biểu thức, dạng chuẩn băm, khung kiểu discrimination tree) ----
    def _key_ids(self, key, limit=None):
        out = []
        c = self.st_cur
        if c.set_key(key.encode()[:500]):
            for v in c.iternext_dup():
                out.append(struct.unpack('>II', v)[1])
                if limit and len(out) >= limit:
                    break
        return out

    def _tree(self, i):
        v = self.st.get(struct.pack('>I', i), db=self.st_tree)
        if v is None:
            return None, []
        j = json.loads(bytes(v))
        return self.S.from_json(j[0]), [self.S.from_json(h) for h in j[1]]

    def parse_query(self, q):
        q = q.strip()
        if q.startswith('theorem ') or q.startswith('lemma ') or q.startswith('example'):
            q = re.sub(r'^(theorem|lemma)\s+\S+|^example', '', q).strip()
        q = q.split(':=')[0]
        if not q.startswith(('(', '{', '[', '⦃', ':')) or (q.startswith('(') and not re.match(r'^\(\s*[^()]*?(?<![:=]):(?![=:])', q)):
            q = ': ' + q
        return self.S.parse_statement(q)

    def struct(self, q, mode='auto', limit=20, max_check=20000):
        """mode: exact (dạng chuẩn), match (kết luận khớp mẫu), sub (mẫu xuất hiện ở đâu đó),
        goal (định lý tổng quát hơn áp dụng được cho mục tiêu cụ thể), auto (exact -> match -> goal -> sub)."""
        if self.st is None:
            return []
        S = self.S
        t, hyps, _ = self.parse_query(q)
        if t is None:
            return []
        t = S.strip_forall(t)
        out, seen = [], set()
        def add(ids, how):
            for i in ids:
                if i not in seen:
                    seen.add(i)
                    r = self.get(i)
                    if r:
                        r['match'] = how
                        out.append(r)
        if mode in ('exact', 'auto'):
            import hashlib
            add(self._key_ids('E' + hashlib.blake2b(S.canon(t).encode(), digest_size=12).hexdigest()), 'exact')
            if hyps:
                add(self._key_ids('N' + S.nf_hash(t, hyps)), 'exact-nf')
            add(self._key_ids('C' + S.nf_hash(t, ())), 'exact-concl' if hyps else 'exact-nf')
            if mode == 'exact' or len(out) >= limit:
                return out[:limit]
        if mode in ('match', 'auto'):
            for kind in ('R', 'T'):
                k = S.query_key(t, kind)
                if not k:
                    continue
                cand = self._key_ids(k, max_check)
                good = []
                for i in cand:
                    if i in seen:
                        continue
                    tt, _ = self._tree(i)
                    if tt is None:
                        continue
                    tt = S.strip_forall(tt)
                    target = tt if kind == 'R' else S.final_target(tt)
                    if S.match(t, target, {}):
                        good.append(i)
                add(sorted(good, key=lambda i: -self.uses_g.degree(i))[:limit], 'match' if kind == 'R' else 'match-target')
            if mode == 'match' or len(out) >= limit:
                return out[:limit]
        if mode in ('goal', 'auto'):
            good = []
            gsize = S.size(t)
            for kind in ('R', 'T'):
                for k in S.generalize_keys(t, kind):
                    if len(good) >= limit * 3:
                        break
                    for i in self._key_ids(k, max_check // 4):
                        if i in seen:
                            continue
                        tt, _ = self._tree(i)
                        if tt is None:
                            continue
                        tt = S.strip_forall(tt)
                        pat = tt if kind == 'R' else S.final_target(tt)
                        ps = S.size(pat)
                        if ps >= max(3, 0.4 * gsize) and S.match(pat, t, {}):
                            good.append((S.specificity(pat), i))
            # định lý cụ thể nhất trước, rồi phổ biến nhất
            good.sort(key=lambda x: (-x[0], -self.uses_g.degree(x[1])))
            add([i for _, i in good][:limit], 'goal')
            if mode == 'goal' or len(out) >= limit:
                return out[:limit]
        if mode in ('sub', 'auto'):
            k = S.query_key(t, 'S')
            if k:
                good = []
                for i in self._key_ids(k, max_check):
                    if i in seen:
                        continue
                    tt, _ = self._tree(i)
                    if tt is not None and any(S.match(t, s_, {}) for s_ in S.subterms(tt)):
                        good.append(i)
                add(sorted(good, key=lambda i: -self.uses_g.degree(i))[:limit], 'sub')
        return out[:limit]

    # ---- suy ngược chỉ bằng truy xuất: mục tiêu -> định lý + các mục tiêu con -> ... ----
    def chain(self, goal, depth=2, width=3, _t=None):
        """Tìm định lý có kết luận khớp mục tiêu, thay biến vào giả thiết để được mục tiêu con,
        rồi tra tiếp từng mục tiêu con (dạng chuẩn trước). Trả về cây {theorem, statement, subgoals:[...]}."""
        S = self.S
        if _t is None:
            t, hyps, _ = self.parse_query(goal)
            if t is None:
                return []
            t = S.strip_forall(t)
            self._chain_hyps = {S.nf_hash(h, ()) for h in hyps}
        else:
            t = _t
        out = []
        cands = self.struct(S.render(t) if _t is not None else goal, 'auto', width * 3)
        for r in cands:
            if r.get('match') == 'sub':
                continue
            tt, hy = self._tree(r['id'])
            if tt is None:
                continue
            tt = S.strip_forall(tt)
            env = {}
            if not (S.match(tt, t, env) or S.match(S.final_target(tt), t, env)):
                # khớp theo dạng chuẩn (giao hoán) mà không khớp nguyên văn: vẫn nhận, không thay biến
                env = {}
            subs = []
            for h in hy:
                g = S.subst(h, env)
                node = dict(goal=S.render(g))
                leaves = [x for x in S.subterms(g) if x[0] != 'a']
                if S.nf_hash(g, ()) in getattr(self, '_chain_hyps', ()):
                    node['from_hypothesis'] = True
                elif all(x[0] == 'v' for x in leaves):
                    node['assume'] = True   # chỉ chứa biến của mục tiêu: là giả thiết người dùng cần có
                elif depth > 1:
                    hit = [i for i in self._key_ids('C' + S.nf_hash(g, ()), 20) if not self._tree(i)[1]][:3]
                    if hit:
                        node['closed_by'] = [self.get(i)['name'] for i in hit]
                    else:
                        node['options'] = self.chain(None, depth - 1, width=2, _t=g)
                subs.append(node)
            out.append(dict(theorem=r['name'], statement=r['statement'], match=r.get('match'), subgoals=subs))
            if len(out) >= width:
                break
        return out

    # ---- ngôn ngữ tự nhiên -> Lean ----
    def _nl_models(self, model):
        if self._nl is None:
            self._nl = {}
        if model in self._nl:
            return self._nl[model]
        vp = os.path.join(self.folder, 'nl_vec_%s.npy' % model)
        if np is None or not os.path.exists(vp):
            self._nl[model] = None
            return None
        V = np.load(vp).astype(np.float32)
        ids = np.load(os.path.join(self.folder, 'nl_ids.npy'))
        AV = np.load(os.path.join(self.folder, 'alias_vec_%s.npy' % model)).astype(np.float32)
        aids = np.load(os.path.join(self.folder, 'alias_ids.npy'))
        asrc = json.load(open(os.path.join(self.folder, 'alias_src.json')))
        if model == 'm2v':
            from model2vec import StaticModel
            enc = StaticModel.from_pretrained(os.path.join(self.folder, 'models', 'potion-retrieval-32M'))
            def embed(q):
                v = enc.encode([q])[0].astype(np.float32)
                return v / (np.linalg.norm(v) + 1e-9)
        else:
            from fastembed import TextEmbedding
            enc = TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir=os.path.join(self.folder, 'models', 'fastembed'),
                                local_files_only=True)
            def embed(q):
                return np.array(next(iter(enc.query_embed([q]))), dtype=np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        ivf = None
        ip = os.path.join(self.folder, 'nl_ivf_%s.npz' % model)
        if os.path.exists(ip):
            z = np.load(ip)
            order = z['order']
            V = np.ascontiguousarray(V[order]); ids = ids[order]   # xếp theo cụm: mỗi cụm là một lát liền
            ivf = dict(C=z['centroids'], off=z['offsets'])
        self._nl[model] = dict(V=V, ids=ids, AV=AV, aids=aids, asrc=np.array(asrc), embed=embed, ivf=ivf)
        return self._nl[model]

    def _vec_top(self, M, q, k, nprobe=48):
        """top-k cosine: IVF (quét ~6% vector) nếu có, không thì quét toàn bộ."""
        ivf = M.get('ivf')
        if ivf is None or os.environ.get('MATHLIB_EXACT_VEC') == '1':
            sc = M['V'] @ q
            top = np.argpartition(-sc, k)[:k]
            return top[np.argsort(-sc[top])]
        cs = ivf['C'] @ q
        probe = np.argpartition(-cs, nprobe)[:nprobe]
        off, V = ivf['off'], M['V']
        rows = np.concatenate([np.arange(off[c], off[c + 1]) for c in probe])
        sc = np.concatenate([V[off[c]:off[c + 1]] @ q for c in probe])
        kk = min(k, len(rows) - 1)
        top = np.argpartition(-sc, kk)[:kk]
        return rows[top[np.argsort(-sc[top])]]

    def ask(self, question, limit=10, model='auto', eval_aliases=True, flow=True, k=200, prior=0.0003, wvec=0.35, kbonus=0.004):
        """Câu hỏi bằng ngôn ngữ tự nhiên (tiếng Anh) hoặc phát biểu Lean -> định lý Lean + chuỗi mảnh ghép.
        Thứ tự: cấu trúc (nếu giống Lean) -> BM25 (Tantivy) + vector -> trộn RRF."""
        t0 = time.perf_counter()
        lists = []
        info = {}
        # câu tự nhiên -> mẫu Lean -> tra cấu trúc (dạng chuẩn băm)
        try:
            import informal as _I
            pats = _I.nl_patterns(question)
        except Exception:
            pats = []
        if pats and self.st is not None:
            pl = []
            for pat in pats:
                for r in self.struct(pat, 'exact', 5):
                    pl.append(r['id'])
            if pl:
                lists.append((pl, 2.0))
                info['nl_patterns'] = pats
        looks_lean = bool(re.search(r'[=≤≥<>∣∑∏∫√‖|→↔∀∃∈⊆^*+]', question)) and not re.search(r'\b(the|of|is|that|every|there)\b', question)
        if looks_lean and self.st is not None:
            sr = self.struct(question, 'auto', limit)
            if sr:
                lists.append(([r['id'] for r in sr], 1.0))
                info['struct'] = len(sr)
        if self.tv_nl is not None:
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9']*", question) if len(w) > 1]
            if words:
                fields = ['text', 'aliases'] + (['eval_aliases'] if eval_aliases else [])
                qq = self.tv_nl.parse_query(' '.join(w.replace("'", '') for w in words), fields,
                                            field_boosts={'text': 1.0, 'aliases': 3.0, 'eval_aliases': 3.0})
                hits = self.tv_nl_s.search(qq, k).hits
                lists.append(([self.tv_nl_s.doc(a)['id'][0] for _, a in hits], 1.0))
        models = (['bge', 'm2v'] if model == 'auto' else [model]) if np is not None else []
        for m in models:
            M = self._nl_models(m)
            if M is None:
                continue
            q = M['embed'](question)
            top = self._vec_top(M, q, k)
            lists.append(([int(M['ids'][j]) for j in top], wvec))
            asc = M['AV'] @ q
            if not eval_aliases:
                asc = np.where(np.isin(M['asrc'], ['100', '1000']), -1, asc)
            atop = np.argsort(-asc)[:20]
            lists.append(([int(M['aids'][j]) for j in atop if asc[j] > 0.6], wvec))
            info['model'] = m
            break
        # trộn Reciprocal Rank Fusion + ưu tiên định lý phổ biến
        fused = {}
        for L, w in lists:
            for r, i in enumerate(L):
                fused[i] = fused.get(i, 0) + w / (60 + r)
        def bonus(i):
            r = self.get(i)
            if not r:
                return -1
            b = prior * math.log1p(self.uses_g.degree(i))
            if r['name'].startswith(('Mathlib.', 'Lean.', 'Aesop.', 'Qq.', 'Std.')) or r['name'].startswith('inst@'):
                b -= kbonus * 3          # nội bộ tactic / meta: người hỏi toán hiếm khi cần
            elif r['kind'] in ('theorem', 'lemma', 'alias'):
                b += kbonus
            return b
        cand = sorted(fused, key=lambda i: -fused[i])[:limit * 5]
        ranked = sorted(cand, key=lambda i: -(fused[i] + bonus(i)))[:limit]
        out = []
        for i in ranked:
            r = self.get(i)
            if not r:
                continue
            r['score'] = round(fused[i], 5)
            if flow:
                r['flow'] = self.flow(i)
            out.append(r)
        info['ms'] = round((time.perf_counter() - t0) * 1000, 2)
        self.last_info = info
        return out

    def flow(self, i, limit=8):
        """Các mảnh mà chứng minh của i dùng tới (định lý/bổ đề trực tiếp, phổ biến trước)."""
        ids = [j for j in self.needs_g[i]]
        recs = [self.get(j) for j in ids]
        recs = [r for r in recs if r and (r['kind'] in ('theorem', 'lemma', 'alias') or r['origin'] in ('to_additive', 'to_dual'))
                and not r['name'].rsplit('.', 1)[-1].startswith(('inst', '_')) and '._' not in r['name']]
        recs.sort(key=lambda r: -r['n_uses'])
        return [dict(name=r['name'], statement=r['statement']) for r in recs[:limit]]

    def proof(self, name_or_id):
        r = self.show(name_or_id if isinstance(name_or_id, str) else self.get(name_or_id)['name'])
        return r.get('source') if r else None

    # ---- đồ thị phụ thuộc (mmap CSR) ----
    def needs(self, name, limit=None):
        i = self.id_of(name)
        return [] if i is None else [self.get(j) for j in list(self.needs_g[i])[:limit]]

    def uses(self, name, limit=None):
        i = self.id_of(name)
        if i is None:
            return []
        ids = sorted(self.uses_g[i], key=lambda j: -self.uses_g.degree(j))[:limit]
        return [self.get(j) for j in ids]

    def tree(self, name, depth=2, direction='needs', limit=5000):
        i = self.id_of(name)
        if i is None:
            return {}
        g = self.needs_g if direction == 'needs' else self.uses_g
        return g.closure(i, depth, limit)


# ------------------------- CLI -------------------------
def fmt(r):
    if not r:
        return ''
    tag = {'to_additive': ' ≈cộng', 'to_dual': ' ≈đối ngẫu'}.get(r.get('origin'), '')
    st = r.get('statement') or ''
    if len(st) > 160:
        st = st[:157] + '...'
    if r.get('match'):
        tag += ' <' + r['match'] + '>'
    return '%-55s %-9s%s  [%s:%s] dùng bởi %d\n    %s' % (r['name'], r['kind'], tag, r.get('module'), r.get('line'),
                                                        r.get('n_uses', 0), st)


PAGE = r'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Tra cứu Mathlib</title>
<style>body{font:15px system-ui,sans-serif;max-width:1100px;margin:20px auto;padding:0 12px}
input,select,button{font-size:15px;padding:6px}#q{width:60%}.r{border-bottom:1px solid #ddd;padding:8px 0}
.n{font-weight:600;cursor:pointer;color:#1a5}.s{font-family:ui-monospace,monospace;white-space:pre-wrap}
.m{color:#777;font-size:13px}pre{background:#f6f6f6;padding:10px;overflow:auto}</style>
<h2>Tra cứu Mathlib (offline)</h2><div id="meta" class="m"></div>
<p><select id="mode"><option value="text">Từ khóa</option><option value="name">Tên</option>
<option value="stmt">Mẫu phát biểu (* = bất kỳ)</option><option value="struct">Cấu trúc / dạng chuẩn (phát biểu Lean)</option><option value="ask">Ngôn ngữ tự nhiên</option>
<option value="uses">Ai dùng X</option><option value="needs">X cần gì</option></select>
<input id="q" autofocus placeholder="vd: continuous compact image"> <button onclick="go()">Tìm</button></p>
<div id="t" class="m"></div><div id="out"></div>
<script>
const $=id=>document.getElementById(id);
fetch('/api/meta').then(r=>r.json()).then(m=>$('meta').textContent='Mathlib '+m.mathlib_commit.slice(0,10)+' · '+m.mathlib_commit_date);
$('q').addEventListener('keydown',e=>{if(e.key=='Enter')go()});
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function go(){const t0=performance.now();fetch('/api/'+$('mode').value+'?q='+encodeURIComponent($('q').value))
.then(r=>r.json()).then(d=>{$('t').textContent=d.results.length+' kết quả, máy chủ '+d.ms.toFixed(2)+' ms';
$('out').innerHTML=d.results.map(r=>'<div class="r"><span class="n" onclick="show(\''+encodeURIComponent(r.name)+'\')">'+esc(r.name)+
'</span> <span class="m">'+r.kind+(r.origin=='to_additive'?' ≈cộng':r.origin=='to_dual'?' ≈đối ngẫu':'')+' · '+esc(r.module)+':'+r.line+' · dùng bởi '+r.n_uses+'</span><div class="s">'+esc(r.statement)+'</div>'+
(r.docstring?'<div class="m">'+esc(r.docstring.slice(0,300))+'</div>':'')+'</div>').join('')})}
function show(n){fetch('/api/show?q='+n).then(r=>r.json()).then(d=>{const r=d.results[0];
$('out').innerHTML='<h3>'+esc(r.name)+'</h3><div class="m">'+r.kind+' · '+esc(r.file)+':'+r.line+(r.origin_name?' · sinh từ '+esc(r.origin_name):'')+'</div>'+
(r.docstring?'<p>'+esc(r.docstring)+'</p>':'')+'<pre>'+esc(r.source||r.statement)+'</pre><div class="m">open: '+esc(r.opens)+'</div><pre>'+esc(r.variables)+'</pre>'+
'<p><a href="#" onclick="$(\'mode\').value=\'needs\';$(\'q\').value=decodeURIComponent(\''+n+'\');go()">X cần gì</a> · <a href="#" onclick="$(\'mode\').value=\'uses\';$(\'q\').value=decodeURIComponent(\''+n+'\');go()">Ai dùng X</a></p>'})}
</script></html>'''


def serve(db, port):
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    from urllib.parse import urlparse, parse_qs

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query).get('q', [''])[0]
            if u.path == '/':
                body, ct = PAGE.encode(), 'text/html; charset=utf-8'
            elif u.path.startswith('/api/'):
                op = u.path[5:]
                t0 = time.perf_counter()
                if op == 'meta':
                    out = db.meta()
                else:
                    fn = {'text': db.text, 'name': db.name, 'stmt': db.stmt, 'struct': db.struct, 'ask': db.ask,
                          'uses': lambda x: db.uses(x, 200), 'needs': db.needs,
                          'show': lambda x: [db.show(x)]}.get(op)
                    res = [r for r in (fn(q) if fn else []) if r]
                    out = {'results': res, 'ms': (time.perf_counter() - t0) * 1000}
                body, ct = json.dumps(out, ensure_ascii=False).encode(), 'application/json; charset=utf-8'
            else:
                self.send_response(404); self.end_headers(); return
            self.send_response(200)
            self.send_header('Content-Type', ct)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    print('Mở trình duyệt: http://127.0.0.1:%d  (Ctrl+C để dừng)' % port)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description='Tra cứu Mathlib offline')
    ap.add_argument('cmd', choices=['ask', 'chain', 'struct', 'name', 'text', 'stmt', 'uses', 'needs', 'tree', 'show', 'serve', 'meta'])
    ap.add_argument('q', nargs='?', default='')
    ap.add_argument('-n', '--limit', type=int, default=20)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--up', action='store_true', help='tree: đi theo chiều "ai dùng"')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--db', default=HERE)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--mode', default='auto', help='struct: exact|match|goal|sub|auto')
    a = ap.parse_args()
    db = MathlibDB(a.db)
    t0 = time.perf_counter()
    if a.cmd == 'serve':
        return serve(db, a.port)
    if a.cmd == 'meta':
        res = db.meta()
    elif a.cmd == 'show':
        res = db.show(a.q)
    elif a.cmd == 'tree':
        d = db.tree(a.q, a.depth, 'uses' if a.up else 'needs')
        res = [dict(depth=dep, **(db.get(i) or {})) for i, dep in sorted(d.items(), key=lambda x: x[1])][:a.limit + 1]
    elif a.cmd == 'ask':
        res = db.ask(a.q, a.limit, flow=True)
    elif a.cmd == 'struct':
        res = db.struct(a.q, a.mode, a.limit)
    elif a.cmd == 'chain':
        res = db.chain(a.q, a.depth)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        print('-- %.2f ms' % ((time.perf_counter() - t0) * 1000))
        return
    elif a.cmd in ('uses', 'needs'):
        res = getattr(db, a.cmd)(a.q)[:a.limit]
    else:
        res = getattr(db, a.cmd)(a.q, a.limit)
    ms = (time.perf_counter() - t0) * 1000
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    if isinstance(res, dict):
        for k, v in res.items():
            if v not in (None, '', 0):
                print('== %s ==\n%s' % (k, v))
    else:
        for r in res:
            print(('  ' * r['depth'] if 'depth' in r else '') + fmt(r))
            if r.get('flow') and r is res[0]:
                print('    luồng (mảnh mà chứng minh dùng):')
                for f in r['flow'][:6]:
                    print('      - %s : %s' % (f['name'], (f['statement'] or '')[:110]))
        print('-- %d kết quả, %.2f ms' % (len(res), ms))


if __name__ == '__main__':
    main()
