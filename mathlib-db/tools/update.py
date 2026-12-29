#!/usr/bin/env python3
"""Cập nhật cơ sở dữ liệu khi Mathlib thay đổi.

  python update.py                      # có mạng: tải commit Mathlib mới nhất rồi dựng lại nếu có thay đổi
  python update.py --src /duong/dan/mathlib4   # không mạng: dùng bản mã nguồn Mathlib đã chép sẵn
  python update.py --check              # chỉ báo có bản mới hay không
  python update.py --force              # dựng lại dù commit không đổi

Cách làm: so commit đang có (bảng meta) với commit mới; nếu khác thì dựng bản mới vào thư mục tạm,
dùng lại vector ngôn ngữ tự nhiên của những khai báo không đổi (chỉ nhúng phần mới/đổi), ghi danh sách
khai báo thêm/bớt/đổi vào changes/<commit>.json, rồi đổi chỗ thư mục một cách nguyên tử (giữ bản cũ ở data.prev).
"""
import argparse, os, sys, subprocess, sqlite3, json, shutil, time, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(cmd, **kw):
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def current_commit(data):
    p = os.path.join(data, 'meta.json')
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get('mathlib_commit')


def decl_digest(data):
    """tên -> băm(phát biểu + mã nguồn), đọc từ LMDB (không cần SQLite)."""
    import lmdb
    env = lmdb.open(os.path.join(data, 'fast', 'kv.lmdb'), readonly=True, lock=False, max_dbs=8)
    rec = env.open_db(b'rec', create=False); full = env.open_db(b'full', create=False)
    out = {}
    with env.begin() as tx:
        fc = tx.cursor(db=full)
        for k, v in tx.cursor(db=rec):
            r = json.loads(v)
            if r.get('origin') == 'hf':
                continue
            f = json.loads(tx.get(k, db=full) or b'{}')
            out[r['name']] = hashlib.blake2b(((r.get('statement') or '') + '\0' + (f.get('source') or '')).encode(),
                                             digest_size=8).hexdigest()
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--src', default=None, help='mã nguồn mathlib4 có sẵn (không cần mạng)')
    ap.add_argument('--repo', default=os.path.join(ROOT, 'src', 'mathlib4'))
    ap.add_argument('--hf', default=os.path.join(ROOT, 'hf', 'MathlibGraph'))
    ap.add_argument('--embed', default='both', help='m2v | bge | both | none')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--keep-sqlite', action='store_true', help='giữ mathlib.db (bước trung gian) trong data/')
    a = ap.parse_args()
    py = sys.executable
    src = a.src
    if src is None:
        src = a.repo
        if not os.path.isdir(os.path.join(src, '.git')):
            os.makedirs(os.path.dirname(src), exist_ok=True)
            run(['git', 'clone', '--depth', '1', 'https://github.com/leanprover-community/mathlib4.git', src])
        else:
            run(['git', '-C', src, 'fetch', '--depth', '1', 'origin', 'master'])
            if not a.check:
                run(['git', '-C', src, 'reset', '--hard', 'FETCH_HEAD'])
    new = subprocess.run(['git', '-C', src, 'rev-parse', 'FETCH_HEAD' if a.check and a.src is None else 'HEAD'],
                         capture_output=True, text=True).stdout.strip()
    old = current_commit(a.data)
    print('commit hiện có:', old, '\ncommit mới    :', new)
    if a.check:
        print('CÓ BẢN MỚI' if new != old else 'Đã là bản mới nhất')
        return
    if new == old and not a.force:
        print('Đã là bản mới nhất, không cần dựng lại.')
        return
    t0 = time.time()
    stage = a.data.rstrip('/') + '.new'
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    hf = [a.hf] if os.path.isdir(a.hf) else []
    run([py, '-I', os.path.join(HERE, 'build_db.py'), src, stage] + hf)
    run([py, '-I', os.path.join(HERE, 'build_nl.py'), src, stage, '--embed', a.embed] + (['--prev', a.data] if os.path.isdir(a.data) else []))
    run([py, '-I', os.path.join(HERE, 'build_fast.py'), stage])
    run([py, '-I', os.path.join(HERE, 'build_struct.py'), stage])
    run([py, '-I', os.path.join(HERE, 'build_ivf.py'), stage])
    meta = dict(sqlite3.connect(os.path.join(stage, 'mathlib.db')).execute('SELECT key, value FROM meta'))
    json.dump(meta, open(os.path.join(stage, 'meta.json'), 'w'), ensure_ascii=False, indent=1)
    for f in ('mathlib_search.py', 'lean_struct.py', 'informal.py'):
        shutil.copy(os.path.join(HERE, f), stage)
    # danh sách thay đổi
    changes = {}
    if old and os.path.isdir(os.path.join(a.data, 'fast', 'kv.lmdb')):
        A = decl_digest(a.data); B = decl_digest(stage)
        changes = dict(old_commit=old, new_commit=new, added=sorted(set(B) - set(A)), removed=sorted(set(A) - set(B)),
                       changed=sorted(n for n in set(A) & set(B) if A[n] != B[n]))
        os.makedirs(os.path.join(stage, 'changes'), exist_ok=True)
        if os.path.isdir(os.path.join(a.data, 'changes')):
            for f in os.listdir(os.path.join(a.data, 'changes')):
                shutil.copy(os.path.join(a.data, 'changes', f), os.path.join(stage, 'changes', f))
        json.dump(changes, open(os.path.join(stage, 'changes', '%s.json' % new[:12]), 'w'), ensure_ascii=False, indent=0)
    # SQLite chỉ là bước trung gian khi dựng: bỏ khỏi bản dùng (giữ nếu --keep-sqlite)
    if not a.keep_sqlite:
        os.remove(os.path.join(stage, 'mathlib.db'))
    # đổi chỗ nguyên tử
    prev = a.data.rstrip('/') + '.prev'
    shutil.rmtree(prev, ignore_errors=True)
    if os.path.isdir(a.data):
        os.rename(a.data, prev)
    os.rename(stage, a.data)
    print('Xong trong %.0f giây. Thêm %d, bớt %d, đổi %d khai báo.' % (
        time.time() - t0, len(changes.get('added', [])), len(changes.get('removed', [])), len(changes.get('changed', []))))


if __name__ == '__main__':
    main()
