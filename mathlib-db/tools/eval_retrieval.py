"""Đánh giá truy xuất: ngôn ngữ tự nhiên -> Lean, và phát biểu Lean -> định lý (dạng chuẩn/cấu trúc).
Dùng: python eval_retrieval.py <thư mục db> [<thư mục mathlib4>]"""
import sys, os, time, json, statistics
DB = sys.argv[1]
sys.path.insert(0, DB)
import mathlib_search as M

NL = [  # (câu hỏi, các tên đúng)
    ("the square root of 2 is irrational", ["irrational_sqrt_two"]),
    ("there are infinitely many prime numbers", ["Nat.infinite_setOf_prime", "Nat.exists_infinite_primes"]),
    ("if a prime divides a product then it divides one of the factors", ["Nat.Prime.dvd_mul", "Prime.dvd_mul"]),
    ("triangle inequality for absolute value", ["abs_add_le", "abs_add", "abs_add_three"]),
    ("addition is commutative", ["add_comm"]),
    ("Fermat's little theorem", ["ZMod.pow_card_sub_one_eq_one", "ZMod.pow_card", "Int.ModEq.pow_card_sub_one_eq_one"]),
    ("Cauchy-Schwarz inequality for inner products", ["abs_real_inner_le_norm", "real_inner_le_norm", "norm_inner_le_norm", "inner_mul_le_norm_mul_norm"]),
    ("intermediate value theorem", ["intermediate_value_Icc", "intermediate_value_Icc'", "intermediate_value_uIcc"]),
    ("mean value theorem", ["exists_deriv_eq_slope", "exists_hasDerivAt_eq_slope", "exists_ratio_deriv_eq_ratio_slope"]),
    ("Rolle's theorem", ["exists_deriv_eq_zero", "exists_hasDerivAt_eq_zero"]),
    ("binomial theorem expansion of (x + y)^n", ["add_pow", "Commute.add_pow"]),
    ("a continuous function on a compact set attains its maximum", ["IsCompact.exists_isMaxOn", "IsCompact.exists_forall_ge"]),
    ("the image of a compact set under a continuous function is compact", ["IsCompact.image", "IsCompact.image_of_continuousOn"]),
    ("a bounded monotone sequence converges to its supremum", ["tendsto_atTop_ciSup", "tendsto_atTop_iSup"]),
    ("Lagrange theorem the order of a subgroup divides the order of the group", ["Subgroup.card_subgroup_dvd_card", "Subgroup.card_dvd_of_le"]),
    ("Wilson's theorem", ["ZMod.wilsons_lemma", "Nat.prime_iff_fac_equiv_neg_one"]),
    ("Bezout identity for gcd", ["Nat.gcd_eq_gcd_ab", "Int.gcd_eq_gcd_ab"]),
    ("Chinese remainder theorem", ["ZMod.chineseRemainder", "Nat.chineseRemainder", "Ideal.quotientInfRingEquivPiQuotient"]),
    ("fundamental theorem of algebra every nonconstant complex polynomial has a root", ["Complex.exists_root"]),
    ("determinant of a product of matrices is the product of determinants", ["Matrix.det_mul"]),
    ("derivative of sine is cosine", ["Real.deriv_sin", "Real.hasDerivAt_sin", "Complex.deriv_sin"]),
    ("exponential of a sum is the product of exponentials", ["Real.exp_add", "Complex.exp_add"]),
    ("square of a real number is nonnegative", ["sq_nonneg", "pow_two_nonneg", "mul_self_nonneg"]),
    ("AM-GM inequality two numbers 2ab at most a squared plus b squared", ["two_mul_le_add_sq", "add_pow_le_pow_mul_pow_of_sq_le_sq", "Real.inner_le_nnorm_mul_nnorm"]),
    ("sum of a finite geometric series", ["geom_sum_eq", "geom_sum_mul", "mul_geom_sum"]),
    ("Cayley-Hamilton theorem", ["Matrix.aeval_self_charpoly"]),
    ("pigeonhole principle", ["Finset.exists_ne_map_eq_of_card_lt_of_maps_to", "Fintype.exists_ne_map_eq_of_card_lt"]),
    ("squeeze theorem for limits", ["tendsto_of_tendsto_of_tendsto_of_le_of_le", "tendsto_of_tendsto_of_tendsto_of_le_of_le'"]),
    ("logarithm of a product is the sum of logarithms", ["Real.log_mul"]),
    ("a group of prime order is cyclic", ["isCyclic_of_prime_card"]),
    ("factorial is positive", ["Nat.factorial_pos"]),
    ("a prime number is at least two", ["Nat.Prime.two_le"]),
]
LEAN = [  # (phát biểu Lean như người dùng gõ, các tên đúng)
    ("Irrational (√2)", ["irrational_sqrt_two"]),
    ("(pp : Nat.Prime p) : p ∣ m * n ↔ p ∣ m ∨ p ∣ n", ["Nat.Prime.dvd_mul"]),
    ("|a + b| ≤ |a| + |b|", ["abs_add_le"]),
    ("a + b = b + a", ["add_comm"]),
    ("b + a = a + b", ["add_comm"]),
    ("x * y = y * x", ["mul_comm"]),
    ("(ha : a ≠ 0) : a ^ (p - 1) = 1", ["ZMod.pow_card_sub_one_eq_one"]),
    ("‖⟪x, y⟫‖ ≤ ‖x‖ * ‖y‖", ["norm_inner_le_norm"]),
    ("det (M * N) = det M * det N", ["Matrix.det_mul"]),
    ("det (A * B) = det B * det A", ["Matrix.det_mul", "Matrix.det_mul_comm"]),
    ("deriv sin = cos", ["Real.deriv_sin"]),
    ("exp (x + y) = exp x * exp y", ["Real.exp_add", "Complex.exp_add"]),
    ("exp (a + b) = exp b * exp a", ["Real.exp_add", "Complex.exp_add"]),
    ("0 ≤ a ^ 2", ["sq_nonneg"]),
    ("a ^ 2 ≥ 0", ["sq_nonneg"]),
    ("(hx : x ≠ 0) (hy : y ≠ 0) : log (x * y) = log x + log y", ["Real.log_mul"]),
    ("(hy : y ≠ 0) (hx : x ≠ 0) : log (x * y) = log x + log y", ["Real.log_mul"]),
    ("0 < n !", ["Nat.factorial_pos"]),
    ("(h : x ≠ 1) : ∑ i ∈ range n, x ^ i = (x ^ n - 1) / (x - 1)", ["geom_sum_eq"]),
    ("(hs : IsCompact s) (hf : Continuous f) : IsCompact (f '' s)", ["IsCompact.image"]),
    ("(x + y) ^ n = ∑ m ∈ range (n + 1), x ^ m * y ^ (n - m) * n.choose m", ["add_pow"]),
    ("a * (b + c) = a * b + a * c", ["mul_add", "left_distrib"]),
    ("(a + b) * c = a * c + b * c", ["add_mul", "right_distrib"]),
    ("2 + 3 = 3 + 2", ["add_comm"]),
    ("exp (1 + 2) = exp 1 * exp 2", ["Real.exp_add", "Complex.exp_add"]),
]

CHAIN = [  # (mục tiêu ghép, định lý chính, các mảnh đóng mục tiêu con)
    ("Continuous (fun x => Real.exp x + Real.sin x)", "Continuous.add", ["Real.continuous_exp", "Real.continuous_sin"]),
    ("(h : 0 < x) : 0 < Real.exp x * x", "mul_pos", ["Real.exp_pos"]),
    ("Irrational (√3)", "Nat.Prime.irrational_sqrt", ["Nat.prime_three"]),
    ("(hs : IsCompact s) : IsCompact (Real.exp '' s)", "IsCompact.image", ["Real.continuous_exp"]),
    ("Continuous (fun x => Real.sin x * Real.cos x)", "Continuous.mul", ["Real.continuous_sin", "Real.continuous_cos"]),
    ("(ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b", "mul_nonneg", []),
    ("0 < Real.exp 1 + Real.exp 2", "add_pos", ["Real.exp_pos"]),
    ("Differentiable ℝ (fun x => Real.exp x * Real.sin x)", "Differentiable.mul", ["Real.differentiable_exp", "Real.differentiable_sin"]),
]


def hits(res, gold):
    names = [r['name'] for r in res]
    for k, n in enumerate(names):
        if n in gold:
            return k + 1
    return None


def summarize(ranks, lat):
    n = len(ranks)
    return dict(n=n, top1=sum(1 for r in ranks if r and r <= 1), top5=sum(1 for r in ranks if r and r <= 5),
                top10=sum(1 for r in ranks if r and r <= 10), median_ms=round(statistics.median(lat), 2),
                p95_ms=round(sorted(lat)[max(0, int(n * 0.95) - 1)], 2))


def main():
    db = M.MathlibDB(DB)
    out = {}
    db.ask('warm up', 3, flow=False)
    for model in [m for m in ('m2v', 'bge') if os.path.exists(os.path.join(DB, 'nl_vec_%s.npy' % m))]:
        db.ask('warm up', 3, model=model, flow=False)
    # 1. câu tự nhiên tự viết
    for mode in ['bm25', 'm2v', 'bge', 'hybrid_m2v', 'hybrid_bge']:
        model = mode.split('_')[-1]
        if model in ('m2v', 'bge') and not os.path.exists(os.path.join(DB, 'nl_vec_%s.npy' % model)):
            continue
        ranks, lat, misses = [], [], []
        for q, gold in NL:
            t = time.perf_counter()
            if mode == 'bm25':
                res = db.ask(q, 10, model='none', flow=False)
            elif mode in ('m2v', 'bge'):
                saved = db.tv_nl; db.tv_nl = None
                res = db.ask(q, 10, model=mode, flow=False); db.tv_nl = saved
            else:
                res = db.ask(q, 10, model=model, flow=False)
            lat.append((time.perf_counter() - t) * 1000)
            r = hits(res, gold); ranks.append(r)
            if not r or r > 5:
                misses.append((q, [x['name'] for x in res[:3]]))
        out['nl_handwritten/' + mode] = summarize(ranks, lat)
        out['nl_handwritten/' + mode]['misses'] = misses
        print(mode, out['nl_handwritten/' + mode]['top1'], out['nl_handwritten/' + mode]['top5'], out['nl_handwritten/' + mode]['median_ms'], flush=True)
    # 2. tên định lý nổi tiếng (docs/100.yaml, 1000.yaml), KHÔNG dùng bí danh của chính bộ này
    q2 = {}
    for name, alias, src in json.load(open(os.path.join(DB, 'aliases.json'))):
        if src in ('100', '1000'):
            q2.setdefault(alias, set()).add(name)
    for mode in ['bm25', 'hybrid_m2v', 'hybrid_bge']:
        model = mode.split('_')[-1]
        if model in ('m2v', 'bge') and not os.path.exists(os.path.join(DB, 'nl_vec_%s.npy' % model)):
            continue
        ranks, lat = [], []
        for q, gold in q2.items():
            t = time.perf_counter()
            res = db.ask(q, 10, model='none' if mode == 'bm25' else model, eval_aliases=False, flow=False)
            lat.append((time.perf_counter() - t) * 1000)
            ranks.append(hits(res, gold))
        out['famous_theorems_100_1000/' + mode] = summarize(ranks, lat)
        print('famous', mode, out['famous_theorems_100_1000/' + mode], flush=True)
    # 3. phát biểu Lean -> dạng chuẩn / cấu trúc
    ranks, lat, exact, rows = [], [], 0, []
    for q, gold in LEAN:
        t = time.perf_counter()
        res = db.struct(q, 'auto', 10)
        lat.append((time.perf_counter() - t) * 1000)
        r = hits(res, gold); ranks.append(r)
        how = res[r - 1]['match'] if r else None
        if how and how.startswith('exact'):
            exact += 1
        rows.append((q, r, how, res[0]['name'] if res else None))
    s = summarize(ranks, lat); s['exact_hits'] = exact; s['rows'] = rows
    out['lean_statement/struct'] = s
    print('struct', {k: v for k, v in s.items() if k != 'rows'})
    # 4. suy ngược ghép mảnh chỉ bằng truy xuất
    ok_main = ok_all = 0; lat = []; rows = []
    for g, thm, pieces in CHAIN:
        t = time.perf_counter(); res = db.chain(g); lat.append((time.perf_counter() - t) * 1000)
        found = next((c for c in res if c['theorem'] == thm), None)
        got = set()
        if found:
            ok_main += 1
            for sg in found['subgoals']:
                got.update(sg.get('closed_by', []))
            if all(p in got for p in pieces):
                ok_all += 1
        rows.append((g, [c['theorem'] for c in res], sorted(got)))
    out['chain'] = dict(n=len(CHAIN), main_theorem_found=ok_main, all_pieces_found=ok_all,
                        median_ms=round(statistics.median(lat), 2), max_ms=round(max(lat), 2), rows=rows)
    print('chain', {k: v for k, v in out['chain'].items() if k != 'rows'})
    json.dump(out, open(os.path.join(DB, 'eval_results.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
