"""Dựng lớp truy xuất nhanh từ mathlib.db: LMDB (tên/id -> bản ghi) và Tantivy (toàn văn).
Dùng: python build_fast.py <thư mục db>"""
import sys, os, time, json, sqlite3, struct, shutil
import lmdb, tantivy

DB = sys.argv[1]
FAST = os.path.join(DB, 'fast')
t0 = time.time()
con = sqlite3.connect(os.path.join(DB, 'mathlib.db'))
mods = dict(con.execute('SELECT id, name FROM modules'))

# ---------- LMDB ----------
p = os.path.join(FAST, 'kv.lmdb')
shutil.rmtree(p, ignore_errors=True); os.makedirs(p)
env = lmdb.open(p, map_size=8 << 30, max_dbs=8, writemap=False, sync=False, metasync=False)
dn = env.open_db(b'name'); dr = env.open_db(b'rec'); dfull = env.open_db(b'full'); dctx = env.open_db(b'ctx')
dshort = env.open_db(b'short', dupsort=True, dupfixed=True); dmeta = env.open_db(b'meta')
with env.begin(write=True) as tx:
    meta = dict(con.execute('SELECT key, value FROM meta'))
    meta['modules'] = mods
    tx.put(b'meta', json.dumps(meta, ensure_ascii=False).encode(), db=dmeta)
    for cid, op, va in con.execute('SELECT id, opens, variables FROM contexts'):
        tx.put(struct.pack('>I', cid), json.dumps([op, va], ensure_ascii=False).encode(), db=dctx)
    mpath = dict(con.execute('SELECT id, path FROM modules'))
    for (i, doc, attrs, ns, cid, oid, src, endl, priv, prot, nonc, depr, simp) in con.execute(
            'SELECT d.id, d.docstring, d.attrs, d.namespace, d.context_id, d.origin_id, s.src, d.end_line, d.private, '
            'd.protected, d.noncomputable, d.deprecated, d.simp FROM decls d LEFT JOIN sources s ON s.id=d.id ORDER BY d.id'):
        tx.put(struct.pack('>I', i), json.dumps(dict(docstring=doc, attrs=attrs, namespace=ns, context_id=cid, origin_id=oid,
                                                      source=src, end_line=endl, private=priv, protected=prot,
                                                      noncomputable=nonc, deprecated=depr, simp=simp),
                                                 ensure_ascii=False, separators=(',', ':')).encode(), db=dfull, append=True)
    sp = []
    for i, sh, nu in con.execute('SELECT id, lower(short), n_uses FROM decls'):
        sp.append((sh.encode()[:500], struct.pack('>II', 0xFFFFFFFF - min(nu, 0xFFFFFFF), i)))
    sp.sort()
    tx.cursor(db=dshort).putmulti(sp, dupdata=True, append=True)
    for (i, name, kind, origin, mid, line, st, doc, nu, nn, ext) in con.execute(
            'SELECT id,name,kind,origin,module_id,line,statement,docstring,n_uses,n_needs,ext_module FROM decls ORDER BY id'):
        k = struct.pack('>I', i)
        tx.put(name.encode(), k, db=dn, overwrite=False)
        tx.put(k, json.dumps(dict(id=i, name=name, kind=kind, origin=origin, module=mods.get(mid) or ext, file=mpath.get(mid), line=line,
                                  statement=st, docstring=(doc[:500] if doc else None), n_uses=nu, n_needs=nn),
                             ensure_ascii=False, separators=(',', ':')).encode(), db=dr, append=True)
env.sync(); env.close()
print('lmdb %.1fs' % (time.time() - t0), flush=True)

# ---------- Tantivy: mã (tên + phát biểu + docstring) ----------
def build_index(path, fields, rows, ngram=False):
    shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
    sb = tantivy.SchemaBuilder()
    sb.add_integer_field('id', stored=True, indexed=True, fast=True)
    sb.add_integer_field('pop', stored=False, indexed=False, fast=True)
    for f, tok in fields:
        sb.add_text_field(f, stored=False, tokenizer_name=tok)
    sc = sb.build()
    ix = tantivy.Index(sc, path=path)
    if ngram:
        ix.register_tokenizer('tri', tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.ngram(3, 3, False)).build())
    w = ix.writer(heap_size=1_500_000_000, num_threads=4)
    for r in rows:
        d = {'id': r[0], 'pop': r[1]}
        for (f, _), v in zip(fields, r[2:]):
            d[f] = v or ''
        w.add_document(tantivy.Document(**d))
    w.commit(); w.wait_merging_threads()

build_index(os.path.join(FAST, 'tantivy_code'), [('name_words', 'default'), ('statement', 'default'), ('docstring', 'en_stem')],
            con.execute('SELECT id, n_uses, name_words, statement, docstring FROM decls'))
print('tantivy_code %.1fs' % (time.time() - t0), flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import informal as I
con.create_function('humanize', 1, lambda n: I.humanize_name(n or ''))
build_index(os.path.join(FAST, 'tantivy_nl'), [('title', 'en_stem'), ('text', 'en_stem'), ('aliases', 'en_stem'), ('eval_aliases', 'en_stem')],
            con.execute('SELECT i.id, d.n_uses, humanize(d.name), i.text, (SELECT group_concat(alias, " . ") FROM aliases a WHERE a.decl_id=i.id '
                        "AND a.source NOT IN ('100','1000')), (SELECT group_concat(alias, ' . ') FROM aliases a WHERE "
                        "a.decl_id=i.id AND a.source IN ('100','1000')) FROM informal i JOIN decls d ON d.id=i.id"))
print('tantivy_nl %.1fs' % (time.time() - t0), flush=True)

# ---------- Tantivy: chuỗi ký hiệu trong phát biểu (3-gram, thay trigram của SQLite) ----------
import re as _re
build_index(os.path.join(FAST, 'tantivy_stmt'), [('st', 'tri')],
            ((i, nu, _re.sub(r'\s+', ' ', st)) for i, nu, st in
             con.execute("SELECT id, n_uses, statement FROM decls WHERE statement IS NOT NULL AND statement != ''")), ngram=True)
print('tantivy_stmt %.1fs' % (time.time() - t0), flush=True)
