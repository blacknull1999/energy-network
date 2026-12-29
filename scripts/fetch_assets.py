#!/usr/bin/env python3
"""Tải các tệp lớn (trọng số, kho Mathlib đóng gói) từ GitHub Release về đúng chỗ trong repo.

Danh sách tệp, đường dẫn đích và SHA-256 nằm trong assets.tsv ở gốc repo.

    python3 scripts/fetch_assets.py                 # tải tất cả
    python3 scripts/fetch_assets.py mathlib-db      # chỉ các tệp có đường dẫn bắt đầu bằng mathlib-db/
    python3 scripts/fetch_assets.py --no-ckpt       # bỏ checkpoint huấn luyện (khoảng 620 MB)
    python3 scripts/fetch_assets.py --check         # chỉ kiểm tra SHA-256 các tệp đã có

Máy không có mạng: tải các tệp trên trang Release bằng máy khác, chép vào thư mục downloads/
ở gốc repo, rồi chạy `python3 scripts/fetch_assets.py --from downloads`.
Chỉ dùng thư viện chuẩn của Python.
"""
import argparse, hashlib, os, shutil, sys, urllib.request

REPO = 'blacknull1999/energy-network'
TAG = 'v0.1.0'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix', nargs='*', help='chỉ lấy tệp có đường dẫn bắt đầu bằng các tiền tố này')
    ap.add_argument('--tag', default=TAG)
    ap.add_argument('--from', dest='src', help='thư mục chứa các tệp đã tải sẵn (không dùng mạng)')
    ap.add_argument('--no-ckpt', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    rows = []
    for line in open(os.path.join(ROOT, 'assets.tsv'), encoding='utf-8'):
        if line.startswith('#') or not line.strip():
            continue
        name, path, digest, size = line.rstrip('\n').split('\t')
        if a.prefix and not any(path.startswith(p) for p in a.prefix):
            continue
        if a.no_ckpt and '/ckpt/' in path:
            continue
        rows.append((name, path, digest, int(size)))
    bad = 0
    for name, path, digest, size in rows:
        dst = os.path.join(ROOT, path)
        if os.path.exists(dst) and os.path.getsize(dst) == size and sha256(dst) == digest:
            print('ok     ', path)
            continue
        if a.check:
            print('THIẾU  ' if not os.path.exists(dst) else 'SAI    ', path)
            bad += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.part_download'
        if a.src:
            shutil.copyfile(os.path.join(a.src, name), tmp)
        else:
            url = f'https://github.com/{REPO}/releases/download/{a.tag}/{name}'
            print('tải   ', url, f'({size / 1e6:.0f} MB)')
            with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
        if os.path.getsize(tmp) != size or sha256(tmp) != digest:
            print('SAI SHA-256:', path)
            os.remove(tmp)
            bad += 1
            continue
        os.replace(tmp, dst)
        print('xong   ', path)
    if bad:
        sys.exit(f'{bad} tệp lỗi hoặc thiếu')
    print('Đủ', len(rows), 'tệp.')
    if any(p.startswith('mathlib-db/pack/') for _, p, _, _ in rows) and not a.check:
        print('Giải nén kho Mathlib: cd mathlib-db && python tools/unpack.py pack')


if __name__ == '__main__':
    main()
