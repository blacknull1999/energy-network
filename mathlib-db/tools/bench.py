"""So sánh các cách lưu trên cùng bộ truy vấn. Dùng: venv/bin/python bench.py <thư mục db> <thư mục làm việc>"""
import sys, os, time, json, random, sqlite3, statistics, shutil, re
import numpy as np

DBDIR, WORK = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, DBDIR)
random.seed(7)
src = sqlite3.connect(os.path.join(DBDIR, 'mathlib.db'))

print('nạp dữ liệu...', flush=True)
D = src.execute('SELECT id, name, kind, statement, docstring, name_words, n_uses FROM decls').fetchall()
E = np.array(src.execute('SELECT src, dst FROM deps').fetchall(), dtype=np.uint32)
N = max(r[0] for r in D) + 1
names = [r[1] for r in D]
ids = [r[0] for r in D]

# ---------- bộ truy vấn ----------
real = [r for r in D if r[3]]
Q_exact = random.sample(names, 2000)
Q_prefix = list({n[:max(4, len(n) // 2)] for n in random.sample([n for n in names if '.' in n], 300)})[:200]
words = ['continuous', 'compact', 'prime', 'derivative', 'integral', 'polynomial', 'matrix', 'determinant', 'group',
         'subgroup', 'finite', 'measure', 'limit', 'filter', 'ideal', 'module', 'linear', 'norm', 'metric', 'sum',
         'product', 'order', 'lattice', 'topology', 'connected', 'convex', 'injective', 'surjective', 'graph', 'cardinal']
Q_text = [' '.join(random.sample(words, 2)) for _ in range(60)]
Q_sub = ['∑ i ∈ Finset.range', "IsCompact (f ''", 'Nat.Prime p', '‖x + y‖', 'Continuous fun', 'deriv (fun',
         '∫ x in', 'Matrix.det', 'Polynomial.eval', '∀ ε > 0', 'Tendsto (fun n', 'Function.Injective',
         'Ideal.span', 'Finset.card', 'LinearMap.ker', 'IsOpen s', 'MeasurableSet', 'orderOf', 'Real.sqrt', 'Complex.exp']
Q_ids = random.sample(ids, 2000)
Q_clo = random.sample([r[0] for r in D if r[2] in ('theorem', 'lemma')], 100)

RES = {}


def timeit(engine, qname, fn, qs, reps=1):
    lat = []
    out = []
    for q in qs:
        t = time.perf_counter()
        r = fn(q)
        lat.append((time.perf_counter() - t) * 1e6)
        out.append(r)
    lat.sort()
    RES.setdefault(engine, {})[qname] = dict(median_us=round(statistics.median(lat), 1),
                                            p95_us=round(lat[int(len(lat) * 0.95) - 1], 1))
    print('  %-10s %-8s median %10.1f µs   p95 %10.1f µs' % (engine, qname, statistics.median(lat),
                                                            lat[int(len(lat) * 0.95) - 1]), flush=True)
    return out


def dirsize(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs)


def want(e):
    return ONLY is None or e in ONLY


# ---------- 1. SQLite thuần (B-tree + FTS5 + trigram, đồ thị bằng SQL) ----------
truth = {}
if want('sqlite') or True:
    con = sqlite3.connect('file:%s?mode=ro' % os.path.join(DBDIR, 'mathlib.db'), uri=True)
    con.execute('PRAGMA mmap_size=4294967296'); con.execute('PRAGMA cache_size=-1000000')
    for _ in con.execute('SELECT count(*) FROM decls'): pass
    e = 'sqlite'
    print(e, flush=True)
    truth['exact'] = timeit(e, 'exact', lambda q: con.execute('SELECT id,name,kind,statement FROM decls WHERE name=?', (q,)).fetchall(), Q_exact)
    timeit(e, 'prefix', lambda q: con.execute('SELECT id,name FROM decls WHERE name>=? AND name<? LIMIT 20', (q, q + '\U0010ffff')).fetchall(), Q_prefix)
    timeit(e, 'text', lambda q: con.execute('SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts,10,2,1) LIMIT 20', (' '.join('"%s"' % w for w in q.split()),)).fetchall(), Q_text)
    truth['sub'] = timeit(e, 'substr', lambda q: con.execute('SELECT rowid FROM tri WHERE tri MATCH ? LIMIT 50', ('{statement} : "%s"' % q.replace('"', '""'),)).fetchall(), Q_sub)
    truth['uses'] = timeit(e, 'uses', lambda q: con.execute('SELECT src FROM deps WHERE dst=?', (q,)).fetchall(), Q_ids)
    truth['clo'] = timeit(e, 'closure', lambda q: con.execute('WITH RECURSIVE c(x) AS (SELECT ? UNION SELECT d.dst FROM deps d JOIN c ON d.src=c.x) SELECT count(*) FROM c', (q,)).fetchone()[0], Q_clo)
    RES[e]['size_MB'] = round(dirsize(os.path.join(DBDIR, 'mathlib.db')) / 1e6)

# ---------- 2. Lai: SQLite + chỉ mục tên trong RAM + mảng kề CSR mmap ----------
if want('hybrid'):
    import mathlib_search as M
    e = 'hybrid'
    print(e, flush=True)
    t = time.perf_counter()
    db = M.MathlibDB(DBDIR, hot=True)
    load = time.perf_counter() - t
    rowq = db.con
    def exact(q):
        i = db._name_idx.get(q)
        return rowq.execute('SELECT id,name,kind,statement FROM decls WHERE id=?', (i,)).fetchall() if i else []
    timeit(e, 'exact', exact, Q_exact)
    timeit(e, 'exact_id', lambda q: db._name_idx.get(q), Q_exact)
    timeit(e, 'uses', lambda q: list(db.uses_g[q]), Q_ids)
    clo = timeit(e, 'closure', lambda q: len(db.needs_g.closure(q)), Q_clo)
    RES[e]['closure_matches_sqlite'] = sum(a == b for a, b in zip(clo, truth['clo']))
    RES[e]['startup_s'] = round(load, 2)
    RES[e]['size_MB'] = round((dirsize(os.path.join(DBDIR, 'mathlib.db')) + 2 * dirsize(os.path.join(DBDIR, 'deps_needs.csr'))) / 1e6)

# ---------- 3. numpy trong RAM (CSR + BFS vector hoá) ----------
if want('numpy'):
    e = 'numpy'
    print(e, flush=True)
    order = np.lexsort((E[:, 1], E[:, 0]))
    S, T = E[order, 0], E[order, 1]
    off = np.zeros(N + 1, dtype=np.int64); np.add.at(off, S.astype(np.int64) + 1, 1); off = np.cumsum(off)
    def clos(q):
        seen = np.zeros(N, dtype=bool); seen[q] = True
        fr = np.array([q], dtype=np.int64)
        while fr.size:
            starts, ends = off[fr], off[fr + 1]
            lens = ends - starts
            if lens.sum() == 0:
                break
            idx = np.repeat(starts - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
            nb = T[idx].astype(np.int64)
            nb = np.unique(nb[~seen[nb]])
            seen[nb] = True
            fr = nb
        return int(seen.sum())
    c2 = timeit(e, 'closure', clos, Q_clo)
    RES[e]['closure_matches_sqlite'] = sum(a == b for a, b in zip(c2, truth['clo']))

# ---------- 4. DuckDB (cột) ----------
if want('duckdb'):
    import duckdb
    e = 'duckdb'
    print(e, flush=True)
    p = os.path.join(WORK, 'mathlib.duckdb')
    if os.path.exists(p): os.remove(p)
    t = time.perf_counter()
    dc = duckdb.connect(p)
    dc.execute("ATTACH '%s' AS s (TYPE sqlite, READ_ONLY)" % os.path.join(DBDIR, 'mathlib.db')) if False else None
    import pyarrow as pa
    tbl = pa.table({'id': [r[0] for r in D], 'name': names, 'kind': [r[2] for r in D], 'statement': [r[3] for r in D],
                    'docstring': [r[4] for r in D], 'name_words': [r[5] for r in D]})
    dc.register('t', tbl); dc.execute('CREATE TABLE decls AS SELECT * FROM t'); dc.unregister('t')
    et = pa.table({'src': E[:, 0], 'dst': E[:, 1]})
    dc.register('e', et); dc.execute('CREATE TABLE deps AS SELECT * FROM e ORDER BY dst'); dc.unregister('e')
    dc.execute('CREATE INDEX dn ON decls(name)'); dc.execute('CREATE INDEX dd ON deps(dst)'); dc.execute('CREATE INDEX ds ON deps(src)')
    fts_ok = True
    try:
        dc.execute('INSTALL fts; LOAD fts;')
        dc.execute("PRAGMA create_fts_index('decls', 'id', 'name_words', 'statement', 'docstring')")
    except Exception as ex:
        fts_ok = False; print('   fts:', ex)
    dc.execute('CHECKPOINT')
    RES[e] = {'build_s': round(time.perf_counter() - t, 1)}
    timeit(e, 'exact', lambda q: dc.execute('SELECT id,name,kind,statement FROM decls WHERE name=?', [q]).fetchall(), Q_exact)
    timeit(e, 'prefix', lambda q: dc.execute('SELECT id,name FROM decls WHERE starts_with(name, ?) LIMIT 20', [q]).fetchall(), Q_prefix)
    if fts_ok:
        timeit(e, 'text', lambda q: dc.execute("SELECT id FROM (SELECT id, fts_main_decls.match_bm25(id, ?) s FROM decls) WHERE s IS NOT NULL ORDER BY s DESC LIMIT 20", [q]).fetchall(), Q_text[:20])
    timeit(e, 'substr', lambda q: dc.execute('SELECT id FROM decls WHERE contains(statement, ?) LIMIT 50', [q]).fetchall(), Q_sub)
    timeit(e, 'uses', lambda q: dc.execute('SELECT src FROM deps WHERE dst=?', [q]).fetchall(), Q_ids[:500])
    timeit(e, 'closure', lambda q: dc.execute('WITH RECURSIVE c(x) USING KEY (x) AS (SELECT ?::UINTEGER UNION SELECT d.dst FROM deps d JOIN c ON d.src=c.x) SELECT count(*) FROM c', [q]).fetchone()[0], Q_clo[:20])
    dc.close()
    RES[e]['size_MB'] = round(dirsize(p) / 1e6)

# ---------- 5. Tantivy (toàn văn viết bằng Rust) ----------
if want('tantivy'):
    import tantivy
    e = 'tantivy'
    print(e, flush=True)
    p = os.path.join(WORK, 'tantivy'); shutil.rmtree(p, ignore_errors=True); os.makedirs(p)
    t = time.perf_counter()
    sb = tantivy.SchemaBuilder()
    sb.add_integer_field('id', stored=True, indexed=True, fast=True)
    sb.add_text_field('name', stored=True, tokenizer_name='raw')
    sb.add_text_field('name_words', stored=False)
    sb.add_text_field('statement', stored=True)
    sb.add_text_field('docstring', stored=False)
    schema = sb.build()
    ix = tantivy.Index(schema, path=p)
    w = ix.writer(heap_size=1_000_000_000, num_threads=4)
    for r in D:
        w.add_document(tantivy.Document(id=r[0], name=r[1], name_words=r[5] or '', statement=r[3] or '', docstring=r[4] or ''))
    w.commit(); w.wait_merging_threads()
    ix.reload()
    RES[e] = {'build_s': round(time.perf_counter() - t, 1)}
    se = ix.searcher()
    def exact(q):
        return [se.doc(a)['id'] for _, a in se.search(tantivy.Query.term_query(schema, 'name', q), 5).hits]
    timeit(e, 'exact', exact, Q_exact)
    def text(q):
        qq = ix.parse_query(' AND '.join(q.split()), ['name_words', 'statement', 'docstring'], field_boosts={'name_words': 10.0, 'statement': 2.0})
        return [a for _, a in se.search(qq, 20).hits]
    timeit(e, 'text', text, Q_text)
    def sub(q):
        qq = tantivy.Query.phrase_query(schema, 'statement', [w for w in re.findall(r'\w+', q)]) if len(re.findall(r'\w+', q)) > 1 else ix.parse_query(q, ['statement'])
        return [a for _, a in se.search(qq, 50).hits]
    timeit(e, 'substr~', sub, Q_sub)
    RES[e]['size_MB'] = round(dirsize(p) / 1e6)
    RES[e]['note'] = 'substr~ là tìm cụm từ theo token, không khớp ký hiệu toán như trigram'

# ---------- 6. LMDB (khoá-giá trị, mmap) ----------
if want('lmdb'):
    import lmdb, struct
    e = 'lmdb'
    print(e, flush=True)
    p = os.path.join(WORK, 'lmdb'); shutil.rmtree(p, ignore_errors=True)
    t = time.perf_counter()
    env = lmdb.open(p, map_size=8 << 30, max_dbs=4, writemap=True, sync=False)
    dn = env.open_db(b'name'); dr = env.open_db(b'rec'); du = env.open_db(b'uses')
    with env.begin(write=True) as tx:
        for r in D:
            k = struct.pack('>I', r[0])
            tx.put(r[1].encode(), k, db=dn, dupdata=False, overwrite=False)
            tx.put(k, json.dumps([r[1], r[2], r[3]], ensure_ascii=False).encode(), db=dr)
        order = np.argsort(E[:, 1], kind='stable')
        dst_sorted = E[order, 1]; src_sorted = E[order, 0]
        bounds = np.flatnonzero(np.r_[True, dst_sorted[1:] != dst_sorted[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            tx.put(struct.pack('>I', int(dst_sorted[a])), src_sorted[a:b].tobytes(), db=du)
    env.sync()
    RES[e] = {'build_s': round(time.perf_counter() - t, 1)}
    rtx = env.begin()
    def exact(q):
        k = rtx.get(q.encode(), db=dn)
        return json.loads(rtx.get(k, db=dr)) if k else None
    timeit(e, 'exact', exact, Q_exact)
    def uses(q):
        v = rtx.get(struct.pack('>I', q), db=du)
        return np.frombuffer(v, dtype=np.uint32) if v else []
    timeit(e, 'uses', uses, Q_ids)
    cur = rtx.cursor(db=dn)
    def prefix(q):
        out = []
        if cur.set_range(q.encode()):
            for k, v in cur:
                if not k.startswith(q.encode()) or len(out) >= 20:
                    break
                out.append(k)
        return out
    timeit(e, 'prefix', prefix, Q_prefix)
    RES[e]['size_MB'] = round(dirsize(p) / 1e6)

# ---------- 7. LadybugDB (đồ thị nhúng, Cypher; nhánh tiếp nối Kùzu) ----------
if want('ladybug'):
    import real_ladybug as lb
    e = 'ladybug'
    print(e, flush=True)
    p = os.path.join(WORK, 'ladybug'); shutil.rmtree(p, ignore_errors=True)
    t = time.perf_counter()
    ldb = lb.Database(p); lc = lb.Connection(ldb)
    lc.execute('CREATE NODE TABLE Decl(id UINT32, name STRING, kind STRING, PRIMARY KEY(id))')
    lc.execute('CREATE REL TABLE Needs(FROM Decl TO Decl)')
    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.table({'id': np.array(ids, dtype=np.uint32), 'name': names, 'kind': [r[2] for r in D]}), os.path.join(WORK, 'n.parquet'))
    pq.write_table(pa.table({'from': E[:, 0], 'to': E[:, 1]}), os.path.join(WORK, 'e.parquet'))
    lc.execute("COPY Decl FROM '%s'" % os.path.join(WORK, 'n.parquet'))
    lc.execute("COPY Needs FROM '%s'" % os.path.join(WORK, 'e.parquet'))
    RES[e] = {'build_s': round(time.perf_counter() - t, 1)}
    try:
        lc.execute('CREATE INDEX nm ON Decl(name)') if False else None
    except Exception:
        pass
    timeit(e, 'exact', lambda q: lc.execute('MATCH (d:Decl) WHERE d.name = $n RETURN d.id, d.kind', {'n': q}).get_all(), Q_exact[:300])
    timeit(e, 'uses', lambda q: lc.execute('MATCH (a:Decl)-[:Needs]->(b:Decl {id: $i}) RETURN a.id', {'i': q}).get_all(), Q_ids[:500])
    timeit(e, 'closure', lambda q: lc.execute('MATCH (a:Decl {id: $i})-[:Needs* 1..30]->(b:Decl) RETURN count(DISTINCT b)', {'i': q}).get_all(), Q_clo[:10])
    RES[e]['size_MB'] = round(dirsize(p) / 1e6)

# ---------- 8. LanceDB (cột Lance + FTS) ----------
if want('lancedb'):
    import lancedb, pyarrow as pa
    e = 'lancedb'
    print(e, flush=True)
    p = os.path.join(WORK, 'lance'); shutil.rmtree(p, ignore_errors=True)
    t = time.perf_counter()
    ldb2 = lancedb.connect(p)
    tb = ldb2.create_table('decls', pa.table({'id': ids, 'name': names, 'kind': [r[2] for r in D],
                                              'statement': [r[3] or '' for r in D], 'text': [(r[5] or '') + ' ' + (r[3] or '') + ' ' + (r[4] or '') for r in D]}))
    tb.create_scalar_index('name', index_type='BTREE')
    tb.create_fts_index('text')
    RES[e] = {'build_s': round(time.perf_counter() - t, 1)}
    timeit(e, 'exact', lambda q: tb.search().where("name = '%s'" % q.replace("'", "''")).limit(5).to_list(), Q_exact[:300])
    timeit(e, 'text', lambda q: tb.search(q, query_type='fts').limit(20).to_list(), Q_text)
    RES[e]['size_MB'] = round(dirsize(p) / 1e6)

json.dump(RES, open(os.path.join(WORK, 'bench_results.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(RES, indent=1, ensure_ascii=False))
