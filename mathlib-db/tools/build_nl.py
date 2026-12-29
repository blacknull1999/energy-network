"""Dựng chỉ mục ngôn ngữ tự nhiên: văn bản phi hình thức, bí danh từ docs/*.yaml, FTS (porter) và vector.
Dùng: python build_nl.py <thư mục mathlib4> <thư mục db> [--embed m2v|bge|both|none]"""
import sys, os, re, time, sqlite3, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import informal as I

ap = argparse.ArgumentParser()
ap.add_argument('mathlib'); ap.add_argument('db')
ap.add_argument('--embed', default='both')
ap.add_argument('--prev', default=None, help='thư mục bản trước để dùng lại vector đã tính')
a = ap.parse_args()
t0 = time.time()
con = sqlite3.connect(os.path.join(a.db, 'mathlib.db'))
name2id = {}
for i, n in con.execute('SELECT id, name FROM decls'):
    name2id.setdefault(n, i)

# ---- bí danh từ docs/*.yaml ----
import yaml
aliases = []   # (id, text, source)
def walk(node, path, src):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, path + [str(k)], src)
    elif isinstance(node, str):
        for nm in re.split(r'[\s,]+', node.strip()):
            if nm in name2id:
                aliases.append((name2id[nm], path[-1], src))
    elif isinstance(node, list):
        for v in node:
            walk(v, path, src)
for f in ('undergrad.yaml', 'overview.yaml'):
    walk(yaml.safe_load(open(os.path.join(a.mathlib, 'docs', f), encoding='utf-8')), [], f.split('.')[0])
for f in ('100.yaml', '1000.yaml'):
    y = yaml.safe_load(open(os.path.join(a.mathlib, 'docs', f), encoding='utf-8'))
    for k, v in y.items():
        if not isinstance(v, dict) or 'title' not in v:
            continue
        ds = []
        if 'decl' in v: ds.append(v['decl'])
        if 'decls' in v: ds += list(v['decls'] or [])
        for nm in ds:
            if isinstance(nm, str) and nm in name2id:
                aliases.append((name2id[nm], v['title'], f.split('.')[0]))
print('aliases', len(aliases), {s: sum(1 for x in aliases if x[2] == s) for s in ('undergrad', 'overview', '100', '1000')})

con.executescript('''
DROP TABLE IF EXISTS aliases; DROP TABLE IF EXISTS informal; DROP TABLE IF EXISTS nl;
CREATE TABLE aliases(decl_id INT, alias TEXT, source TEXT);
CREATE INDEX aliases_decl ON aliases(decl_id);
CREATE TABLE informal(id INTEGER PRIMARY KEY, text TEXT);
''')
con.executemany('INSERT INTO aliases VALUES(?,?,?)', aliases)
id2name = {v: k for k, v in name2id.items()}
json.dump([[id2name[i], t, s_] for i, t, s_ in aliases], open(os.path.join(a.db, 'aliases.json'), 'w'), ensure_ascii=False)
al_ok, al_eval = {}, {}
for i, t, s in aliases:
    (al_eval if s in ('100', '1000') else al_ok).setdefault(i, []).append(t)

rows = con.execute("SELECT id, name, statement, docstring FROM decls WHERE origin != 'hf' OR docstring IS NOT NULL").fetchall()
inf = [(i, I.informal(n, st, doc)) for i, n, st, doc in rows]
con.executemany('INSERT INTO informal VALUES(?,?)', inf)
con.executescript('''
CREATE VIRTUAL TABLE nl USING fts5(text, aliases, eval_aliases, tokenize="porter unicode61 remove_diacritics 2");
''')
con.executemany('INSERT INTO nl(rowid, text, aliases, eval_aliases) VALUES(?,?,?,?)',
                [(i, t, ' . '.join(al_ok.get(i, [])), ' . '.join(al_eval.get(i, []))) for i, t in inf])
con.execute("INSERT INTO nl(nl) VALUES('optimize')")
con.commit()
print('fts %.1fs' % (time.time() - t0), flush=True)

def text_key(name, text):
    import hashlib
    return hashlib.blake2b((name + '\0' + text[:512]).encode(), digest_size=16).digest()


def reuse_prev(model, keys_new):
    """trả về (mảng vector hoặc None, danh sách chỉ số cần nhúng mới)."""
    import numpy as np
    if not a.prev:
        return None, list(range(len(keys_new)))
    pv = os.path.join(a.prev, 'nl_vec_%s.npy' % model)
    pk = os.path.join(a.prev, 'nl_keys.npy')
    if not (os.path.exists(pv) and os.path.exists(pk)):
        return None, list(range(len(keys_new)))
    V = np.load(pv, mmap_mode='r'); K = np.load(pk)
    pos = {bytes(k): j for j, k in enumerate(K)}
    out = np.zeros((len(keys_new), V.shape[1]), dtype=np.float16)
    todo = []
    for j, k in enumerate(keys_new):
        p_ = pos.get(k)
        if p_ is None:
            todo.append(j)
        else:
            out[j] = V[p_]
    return out, todo


if a.embed != 'none':
    import numpy as np
    ids = np.array([i for i, _ in inf], dtype=np.uint32)
    texts = [t[:512] for _, t in inf]
    nmap = dict(con.execute('SELECT id, name FROM decls'))
    keys_new = [text_key(nmap[i], t) for i, t in inf]
    np.save(os.path.join(a.db, 'nl_keys.npy'), np.frombuffer(b''.join(keys_new), dtype='S16'))
    np.save(os.path.join(a.db, 'nl_ids.npy'), ids)
    al_ids = np.array([i for i, t, s in aliases], dtype=np.uint32)
    al_src = [s for i, t, s in aliases]
    al_txt = [t for i, t, s in aliases]
    np.save(os.path.join(a.db, 'alias_ids.npy'), al_ids)
    json.dump(al_src, open(os.path.join(a.db, 'alias_src.json'), 'w'))
    if a.embed in ('m2v', 'both'):
        from model2vec import StaticModel
        import shutil
        mdir = os.path.join(a.db, 'models', 'potion-retrieval-32M')
        if not os.path.isdir(mdir) and a.prev and os.path.isdir(os.path.join(a.prev, 'models', 'potion-retrieval-32M')):
            shutil.copytree(os.path.join(a.prev, 'models', 'potion-retrieval-32M'), mdir)
        if os.path.isdir(mdir):
            m = StaticModel.from_pretrained(mdir)
        else:
            m = StaticModel.from_pretrained('minishlab/potion-retrieval-32M')
            m.save_pretrained(mdir)
        base, todo = reuse_prev('m2v', keys_new)
        v = m.encode([texts[j] for j in todo], batch_size=2048, show_progress_bar=False) if todo else np.zeros((0, 512))
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        if base is None:
            base = v.astype(np.float16)
        elif todo:
            base[todo] = v.astype(np.float16)
        print('m2v nhúng mới', len(todo), 'dùng lại', len(keys_new) - len(todo))
        v = base
        np.save(os.path.join(a.db, 'nl_vec_m2v.npy'), v.astype(np.float16))
        va = m.encode(al_txt); va = va / (np.linalg.norm(va, axis=1, keepdims=True) + 1e-9)
        np.save(os.path.join(a.db, 'alias_vec_m2v.npy'), va.astype(np.float16))
        print('m2v', v.shape, '%.1fs' % (time.time() - t0), flush=True)
    if a.embed in ('bge', 'both'):
        from fastembed import TextEmbedding
        import shutil
        cache = os.path.join(a.db, 'models', 'fastembed')
        if not os.path.isdir(cache) and a.prev and os.path.isdir(os.path.join(a.prev, 'models', 'fastembed')):
            shutil.copytree(os.path.join(a.prev, 'models', 'fastembed'), cache)
        m = TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir=cache, threads=os.cpu_count(),
                          local_files_only=os.path.isdir(cache))
        base, todo = reuse_prev('bge', keys_new)
        v = np.array(list(m.embed([texts[j] for j in todo], batch_size=256)), dtype=np.float32) if todo else np.zeros((0, 384))
        if base is None:
            base = v.astype(np.float16)
        elif todo:
            base[todo] = v.astype(np.float16)
        print('bge nhúng mới', len(todo), 'dùng lại', len(keys_new) - len(todo))
        v = base
        np.save(os.path.join(a.db, 'nl_vec_bge.npy'), v.astype(np.float16))
        va = np.array(list(m.embed(al_txt)), dtype=np.float32)
        np.save(os.path.join(a.db, 'alias_vec_bge.npy'), va.astype(np.float16))
        print('bge', v.shape, '%.1fs' % (time.time() - t0), flush=True)
print('done %.1fs' % (time.time() - t0))
