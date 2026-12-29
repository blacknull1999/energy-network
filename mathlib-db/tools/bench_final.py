"""Đo độ trễ của các lớp cuối cùng (không SQLite). Dùng: python bench_final.py <thư mục data>"""
import sys, os, time, random, statistics, json
DB = sys.argv[1]; sys.path.insert(0, DB)
import mathlib_search as M
random.seed(3)
t = time.perf_counter(); db = M.MathlibDB(DB); start = time.perf_counter() - t
names = list(db.name_index().keys()); db._name_idx = None
Qn = random.sample(names, 2000); Qi = [db.id_of(n) for n in Qn]
R = {'startup_ms': round(start * 1000, 1)}
for q in Qn: db.show(q)  # làm nóng bộ nhớ đệm trang (lần đầu đọc từ đĩa)
def b(label, fn, qs):
    L = []
    for q in qs:
        t = time.perf_counter(); fn(q); L.append((time.perf_counter() - t) * 1e6)
    L.sort(); R[label] = dict(median_us=round(statistics.median(L), 1), p95_us=round(L[int(len(L) * .95) - 1], 1))
    print('%-28s median %10.1f µs  p95 %10.1f µs' % (label, R[label]['median_us'], R[label]['p95_us']), flush=True)
b('tên → id (LMDB)', db.id_of, Qn)
b('tên → bản ghi (LMDB)', db.get, Qn)
b('bản ghi đầy đủ + chứng minh', db.show, Qn[:500])
b('tiền tố tên', lambda q: db.name(q[:max(4, len(q)//2)], 20), Qn[:300])
b('ai dùng X (mmap)', lambda i: list(db.uses_g[i]), Qi)
b('X cần gì (mmap)', lambda i: list(db.needs_g[i]), Qi)
b('bao đóng phụ thuộc', lambda i: db.needs_g.closure(i), Qi[:100])
words = ['continuous compact', 'prime infinite', 'derivative sin', 'matrix determinant', 'subgroup index', 'integral measure',
         'polynomial root', 'ideal maximal', 'norm triangle', 'limit sequence']
b('từ khoá BM25 (Tantivy)', lambda q: db.text(q, 20), words * 5)
subs = ['∑ i ∈ Finset.range', "IsCompact (f ''", 'Nat.Prime p', '‖x + y‖', 'deriv (fun', 'Matrix.det', 'Real.sqrt', 'Complex.exp']
b('chuỗi ký hiệu (Tantivy 3-gram)', lambda q: db.stmt(q, 20), subs * 5)
lean = ['a + b = b + a', 'Irrational (√2)', 'det (M * N) = det M * det N', 'exp (x + y) = exp x * exp y', '0 ≤ a ^ 2',
        '(hx : x ≠ 0) (hy : y ≠ 0) : log (x * y) = log x + log y', '|a + b| ≤ |a| + |b|', 'deriv sin = cos']
b('cấu trúc: dạng chuẩn băm', lambda q: db.struct(q, 'exact', 10), lean * 10)
b('cấu trúc: khớp mẫu', lambda q: db.struct(q, 'match', 10), lean * 3)
b('suy ngược ghép mảnh (chain)', db.chain, ['Continuous (fun x => Real.exp x + Real.sin x)', '(h : 0 < x) : 0 < Real.exp x * x',
                                            "(hs : IsCompact s) : IsCompact (Real.exp '' s)", 'Irrational (√3)'] * 3)
nl = ['the square root of 2 is irrational', 'mean value theorem', 'there are infinitely many primes', 'Cauchy-Schwarz inequality']
b('ngôn ngữ tự nhiên: BM25', lambda q: db.ask(q, 10, model='none', flow=False), nl * 5)
for m in ('m2v', 'bge'):
    if os.path.exists(os.path.join(DB, 'nl_vec_%s.npy' % m)):
        db.ask('warm', 3, model=m, flow=False)
        b('ngôn ngữ tự nhiên: lai %s' % m, lambda q: db.ask(q, 10, model=m, flow=False), nl * 5)
json.dump(R, open(os.path.join(DB, 'bench_final.json'), 'w'), ensure_ascii=False, indent=1)
