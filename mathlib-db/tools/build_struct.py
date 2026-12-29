"""Dựng chỉ mục cấu trúc vào LMDB: cây biểu thức + khoá dạng chuẩn/khung.
Dùng: python build_struct.py <thư mục db>"""
import sys, os, re, json, time, sqlite3, struct, shutil
from multiprocessing import Pool
import lmdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_struct as S

DB = sys.argv[1]
BIND = re.compile(r'[({\[⦃]\s*((?:' + S.ATOM + r'\s+)*' + S.ATOM + r')\s*:')


def work(args):
    i, st, vs = args
    loc = set()
    for m in BIND.finditer(vs or ''):
        loc.update(m.group(1).split())
    try:
        t, hyps, _ = S.parse_statement(st, loc)
    except Exception:
        return None
    if t is None or t == ('c', '?'):
        return None
    keys = S.index_keys(t)
    keys.add('N' + S.nf_hash(t, hyps))
    keys.add('C' + S.nf_hash(t, ()))
    return i, json.dumps([S.to_json(t), [S.to_json(h) for h in hyps]], ensure_ascii=False, separators=(',', ':')), sorted(keys)


def main():
    t0 = time.time()
    con = sqlite3.connect(os.path.join(DB, 'mathlib.db'))
    pop = dict(con.execute('SELECT id, n_uses FROM decls'))
    rows = con.execute('SELECT d.id, d.statement, c.variables FROM decls d LEFT JOIN contexts c ON c.id=d.context_id '
                       "WHERE d.statement IS NOT NULL AND d.statement != '' ORDER BY d.id").fetchall()
    with Pool(os.cpu_count()) as pool:
        res = [r for r in pool.imap(work, rows, chunksize=500) if r]
    print('parsed', len(res), 'of', len(rows), '%.1fs' % (time.time() - t0), flush=True)
    p = os.path.join(DB, 'fast', 'struct.lmdb')
    shutil.rmtree(p, ignore_errors=True); os.makedirs(p)
    env = lmdb.open(p, map_size=8 << 30, max_dbs=4, writemap=False, sync=False, metasync=False)
    dt = env.open_db(b'tree')
    dk = env.open_db(b'key', dupsort=True, dupfixed=True)
    pairs = []
    with env.begin(write=True) as tx:
        for i, tj, keys in res:
            tx.put(struct.pack('>I', i), tj.encode(), db=dt, append=True)
            v = struct.pack('>II', 0xFFFFFFFF - min(pop.get(i, 0), 0xFFFFFFF), i)  # phổ biến trước
            for k in keys:
                pairs.append((k.encode()[:500], v))
        pairs.sort()
        cur = tx.cursor(db=dk)
        cur.putmulti(pairs, dupdata=True, append=True)
    env.sync()
    with env.begin() as tx:
        nkeys = tx.stat(dk)['entries']
    env.close()
    print('lmdb entries', nkeys, 'pairs', len(pairs), '%.1fs' % (time.time() - t0), flush=True)
    json.dump(dict(parsed=len(res), statements=len(rows), index_pairs=len(pairs)),
              open(os.path.join(DB, 'fast', 'struct_stats.json'), 'w'))


if __name__ == '__main__':
    main()
