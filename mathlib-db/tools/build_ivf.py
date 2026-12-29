"""Chỉ mục vector IVF (k-means cầu) để tìm theo nghĩa nhanh ~1 ms thay vì quét 305 nghìn vector.
Dùng: python build_ivf.py <thư mục data> [m2v|bge ...]"""
import sys, os, time
import numpy as np

DB = sys.argv[1]
models = sys.argv[2:] or [m for m in ('m2v', 'bge') if os.path.exists(os.path.join(DB, 'nl_vec_%s.npy' % m))]
rng = np.random.default_rng(0)
for m in models:
    t0 = time.time()
    V = np.load(os.path.join(DB, 'nl_vec_%s.npy' % m)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    n, d = V.shape
    K = 512
    C = V[rng.choice(n, K, replace=False)].copy()
    S = V[rng.choice(n, min(n, 60000), replace=False)]
    for it in range(10):
        a = np.argmax(S @ C.T, axis=1)
        for k in range(K):
            mk = S[a == k]
            if len(mk):
                c = mk.sum(0); C[k] = c / (np.linalg.norm(c) + 1e-9)
    assign = np.empty(n, dtype=np.int32)
    for s in range(0, n, 50000):
        assign[s:s + 50000] = np.argmax(V[s:s + 50000] @ C.T, axis=1)
    order = np.argsort(assign, kind='stable').astype(np.int32)
    offsets = np.searchsorted(assign[order], np.arange(K + 1)).astype(np.int64)
    np.savez(os.path.join(DB, 'nl_ivf_%s.npz' % m), centroids=C.astype(np.float32), order=order, offsets=offsets)
    print(m, 'IVF', K, 'cụm, %.1fs' % (time.time() - t0), flush=True)
