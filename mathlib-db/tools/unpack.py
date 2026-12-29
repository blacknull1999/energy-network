#!/usr/bin/env python3
"""Ghép và giải nén gói dữ liệu (chỉ cần Python chuẩn, không cần mạng).

  python unpack.py <thư mục chứa manifest.json và các phần> [<thư mục đích, mặc định: thư mục cha của tools>]
"""
import sys, os, json, hashlib, tarfile

src = os.path.abspath(sys.argv[1])
dst = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
man = json.load(open(os.path.join(src, 'manifest.json')))
print('Kiểm tra %d phần...' % len(man['parts']))
for p in man['parts']:
    h = hashlib.sha256(open(os.path.join(src, p['name']), 'rb').read()).hexdigest()
    if h != p['sha256']:
        sys.exit('LỖI: %s bị hỏng hoặc thiếu (sha256 không khớp)' % p['name'])


class Cat:
    def __init__(self, names):
        self.names = list(names); self.f = None

    def read(self, n=-1):
        out = b''
        while n < 0 or len(out) < n:
            if self.f is None:
                if not self.names:
                    break
                self.f = open(self.names.pop(0), 'rb')
            b = self.f.read(-1 if n < 0 else n - len(out))
            if not b:
                self.f.close(); self.f = None
                continue
            out += b
        return out


with tarfile.open(fileobj=Cat(os.path.join(src, p['name']) for p in man['parts']), mode='r|gz') as tar:
    for m in tar:
        if m.name.startswith('/') or '..' in m.name.split('/'):
            continue
        try:
            tar.extract(m, dst, filter='data')
        except TypeError:
            tar.extract(m, dst)
print('Đã giải nén vào', os.path.join(dst, 'data'), '(commit Mathlib %s)' % man['commit'])
