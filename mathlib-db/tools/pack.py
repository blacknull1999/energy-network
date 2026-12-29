#!/usr/bin/env python3
"""Đóng gói thư mục data/ thành các phần .tar.gz <= 95 MB (vừa giới hạn 100 MB/tệp của GitHub,
và chép được qua USB/ổ ngoài) kèm manifest SHA-256. Giải nén bằng unpack.py (chỉ cần Python chuẩn).

  python pack.py <thư mục data> <thư mục đầu ra> [--part-mb 95]
"""
import sys, os, tarfile, hashlib, json, argparse, tempfile, shutil, sqlite3

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--part-mb', type=int, default=95)
ap.add_argument('--skip', default='__pycache__,mathlib.db,mathlib.core.bak,eval_retrieval.py,bench_final.py,build_ivf.py', help='bỏ qua các tên này')
a = ap.parse_args()
data = os.path.abspath(a.data)
os.makedirs(a.out, exist_ok=True)
commit = json.load(open(os.path.join(data, 'meta.json')))['mathlib_commit'][:12]
skip = set(a.skip.split(','))

# LMDB: bản sao gọn (tệp thật, không thưa)
tmp = tempfile.mkdtemp(prefix='mdbpack')
compact = {}
try:
    import lmdb
    raise ImportError  # tệp LMDB được dựng không thưa (writemap=False) nên chép thẳng
    for sub in ('kv.lmdb', 'struct.lmdb'):
        p = os.path.join(data, 'fast', sub)
        if os.path.isdir(p):
            q = os.path.join(tmp, sub); os.makedirs(q)
            env = lmdb.open(p, readonly=True, lock=False, max_dbs=4)
            env.copy(q, compact=True); env.close()
            compact[os.path.join('fast', sub, 'data.mdb')] = os.path.join(q, 'data.mdb')
except ImportError:
    pass


class PartWriter:
    def __init__(self, base, size):
        self.base, self.size, self.n, self.f, self.cur, self.parts = base, size, 0, None, 0, []
        self._open()

    def _open(self):
        if self.f:
            self.f.close()
        name = '%s.part%03d' % (self.base, self.n)
        self.parts.append(name)
        self.f = open(name, 'wb'); self.cur = 0; self.n += 1

    def write(self, b):
        mv = memoryview(b)
        while mv:
            room = self.size - self.cur
            if room == 0:
                self._open(); room = self.size
            k = min(room, len(mv))
            self.f.write(mv[:k]); self.cur += k; mv = mv[k:]
        return len(b)

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()


base = os.path.join(a.out, 'mathlib-db-%s.tar.gz' % commit)
pw = PartWriter(base, a.part_mb * 1024 * 1024)
files = []
with tarfile.open(fileobj=pw, mode='w|gz', compresslevel=6) as tar:
    for dp, dns, fns in os.walk(data, followlinks=True):
        dns[:] = sorted(d for d in dns if d not in skip)
        for fn in sorted(fns):
            if fn in skip or fn == 'lock.mdb':
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, data)
            src = compact.get(rel, full)
            tar.add(os.path.realpath(src), arcname=os.path.join('data', rel), recursive=False)
            files.append((rel, os.path.getsize(src)))
pw.close()
shutil.rmtree(tmp, ignore_errors=True)
man = dict(commit=commit, format='tar.gz chia phần; ghép theo thứ tự part000, part001, ...',
           parts=[dict(name=os.path.basename(p), bytes=os.path.getsize(p),
                       sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest()) for p in pw.parts],
           files=[dict(path=r, bytes=s) for r, s in files])
man['total_compressed_bytes'] = sum(p['bytes'] for p in man['parts'])
man['total_unpacked_bytes'] = sum(f['bytes'] for f in man['files'])
json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
print('%d phần, nén %.0f MB, giải nén %.0f MB' % (len(pw.parts), man['total_compressed_bytes'] / 1e6, man['total_unpacked_bytes'] / 1e6))
