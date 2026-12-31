# Báo cáo: tìm hướng chứng minh bằng mạng nơ-ron lỏng (CfC) và tối ưu năng lượng trên Mathlib

Ngày 29/12/2026. Mọi con số dưới đây đo trên máy làm việc 4 nhân CPU, không GPU, 15 GB RAM.

## 1. Tóm tắt

- Hệ thống chạy được từ đầu đến cuối, offline: nhận một phát biểu Lean, trả về bổ đề nên dùng, luồng ghép mảnh, vài hướng thay thế, phác thảo tactic, và báo nếu phát biểu đã có trong Mathlib. Mỗi lần gợi ý khoảng 1 giây.
- Trên định lý bị giấu chứng minh (tập `random`, 1.983 định lý), cả hệ tìm đúng **38,3%** tiền đề trong 5 gợi ý đầu và **51,2%** trong 16 gợi ý đầu, so với 24,9% và 35,9% của TF-IDF.
- Trên các tệp nguồn bị giấu hẳn (tập `novel`, khó hơn nhiều): 22,4% trong top 5, 30,8% trong top 16 (TF-IDF: 9,1% và 14,4%).
- Khâu năng lượng (xếp lại 32 ứng viên) là phần có ích: top 5 tăng 34,1% → 38,3%, MRR 0,382 → 0,432.
- **Nói thẳng:** phần "lỏng" (CfC) và suy luận Langevin **chưa** cho kết quả tốt hơn bản đối chứng đơn giản (DeepSets, một lượt chấm). Chênh lệch nằm trong mức nhiễu. Langevin hữu ích để đưa ra nhiều hướng thay thế, không phải để xếp hạng chính xác hơn.
- Thử thật trên bài **chưa có lời giải lúc huấn luyện**: 33 `proof_wanted` của Mathlib tháng 2/2026; 7 bài trong số đó nay đã được chứng minh trong Mathlib hiện tại. Với `Matrix.det_map'`, bổ đề chính `Matrix.det_map` đứng hạng 1; với `Matrix.trace_map'`, `Matrix.trace_map` đứng hạng 3 khi dùng kho Mathlib hiện tại (hạng 25 với kho tháng 2). 4 bài còn lại cần bổ đề được tạo ra sau tháng 2 (ví dụ `CartanMatrix.E_six_eq`, `Manifold.IsImmersion.contMDiff`), nên mô hình không thể đoán ra: nó chỉ ghép được những mảnh đã tồn tại.
- Kiểm tra bằng Lean (Lean 4.28 + Mathlib 16/2/2026, bản có đồ dựng sẵn mới nhất tải được; bản hôm nay không tải được): với 8 tiền đề gợi ý và một kịch bản tactic đơn giản, Lean chứng minh lại được 24/150 định lý `random` và 28/150 định lý `novel`. Không có tiền đề chỉ được 3/150; TF-IDF 17 và 23; tiền đề thật của chứng minh 31 và 44.

## 2. Học từ repo Enso

Enso (bản tái hiện Kona 1.0, 96,6% Sudoku) là mô hình năng lượng kiểu JEPA: bộ mã hoá ngữ cảnh, bộ mã hoá mục tiêu EMA, bộ dự đoán nhỏ, bộ giải mã; năng lượng = ‖z_pred − z_target‖²; VICReg chống sụp biểu diễn; phạt vi phạm ràng buộc; lúc suy luận chạy Langevin trên biến ẩn z với nhiều chuỗi, nhiễu giảm dần, lấy chuỗi năng lượng thấp nhất. Repo không có mạng nơ-ron lỏng. Các bài học trong nhật ký huấn luyện của Enso đã áp dụng ở đây:

| Bài học Enso | Áp dụng |
|---|---|
| Năng lượng lúc suy luận phải khớp lúc huấn luyện | cùng một hàm E(m) dùng cho huấn luyện (so thật với hỏng) và cho Langevin |
| z phải mang thông tin nhưng không quá nhiều | biến chọn m = sigmoid(z) khởi tạo từ điểm của lượt chấm đầu, thêm nhiễu |
| Ràng buộc phải được thấy lúc huấn luyện | số hạng kích cỡ chuỗi (Σm − n̂)² học cùng mô hình |
| Lưu checkpoint theo thước đo thật | bộ truy xuất lưu theo R@16 trên tập kiểm định |
| Số hạng JEPA dự đoán biểu diễn mục tiêu | ‖P(h_K) − g‖²: trạng thái cuối của chuỗi phải "giải thích" được mục tiêu |

Phần CfC lấy từ Hasani và cs. (arXiv 2106.13898): h(t) = σ(−f_a·t + f_b)·g + (1 − σ(…))·k. Thời gian trôi t của mỗi bước = mức chọn × khoảng cách tầng DAG, nên bổ đề không được chọn gần như không làm đổi trạng thái.

## 3. Các hướng nghiên cứu liên quan

- LeanHammer (arXiv 2506.07477): chọn tiền đề bằng mã hoá kép, InfoNCE τ = 0,05, danh sách đen 479 bổ đề logic cơ bản; R@16 = 63,5%, R@32 = 72,7% với 82 triệu tham số, cần khoảng 6,5 ngày GPU A6000.
- Kết hợp chữ và đồ thị (arXiv 2510.23637): RGCN trên đồ thị phụ thuộc, R@10 39,6% → 50,3% trên LeanDojo; phần đóng góp của đồ thị chưa rõ trong ablation.
- DAPS (arXiv 2610.41536): hàng xóm 1–2 bước trong đồ thị và mục tiêu tương phản theo nhóm; R@16 66% (random), 78,7% (heldout).
- Mục tiêu theo nhóm (mọi tiền đề của một chứng minh cùng là dương tính) được dùng ở đây.

Các con số trên không so trực tiếp được với của mình: khác commit Mathlib, khác cách lấy tiền đề (họ có cả tiền đề ẩn trong `simp`), khác cách chia tập, và mô hình của họ lớn hơn, được khởi tạo từ mô hình đã huấn luyện sẵn.

## 4. Dữ liệu

| | Số lượng |
|---|---|
| Khai báo trích từ mã nguồn (commit `534cf0b`, 2/2/2026) | 219.201 |
| Kho tiền đề (định lý, sau khi lọc) | 168.811 |
| Định lý có ít nhất một tiền đề tường minh | 128.736 (trung bình 3,0 tiền đề) |
| Có chuỗi tactic | 52,7% |
| Tập `random` / `novel` / `val` / `stage2` | 2.000 / 2.373 (60 tệp) / 1.000 / 16.000 |
| Kho Mathlib hiện tại (từ `mathlib-db`, commit `e15f7cd`) | 210.100, trong đó 50.190 mới so với tháng 2 |

Tiền đề "đúng" = các định lý được nêu tên trong chứng minh (cạnh `is_explicit` của MathlibGraph). Tiền đề mà `simp` tự tìm không được tính, nên con số recall là giới hạn dưới so với việc chứng minh thật cần gì.

## 5. Kết quả

### 5.1 Tìm lại tiền đề của định lý bị giấu chứng minh (% tiền đề tìm thấy)

Tập `random` (1.983 định lý):

| Phương pháp | R@1 | R@5 | R@10 | R@16 | R@32 | MRR |
|---|---|---|---|---|---|---|
| Phổ biến nhất (đồ thị) | 0,1 | 0,5 | 0,7 | 1,1 | 2,1 | 0,009 |
| TF-IDF trên token Lean | 11,3 | 24,9 | 31,8 | 35,9 | 42,0 | 0,294 |
| Bộ truy xuất dày (15 triệu tham số) | 15,9 | 34,1 | 42,1 | 48,0 | 56,2 | 0,382 |
| Trộn RRF dày + từ khoá | 16,1 | 32,2 | 38,9 | 44,4 | 53,6 | 0,380 |
| + năng lượng DeepSets, một lượt | 18,1 | 38,3 | 46,4 | 51,0 | 54,4 | 0,429 |
| + năng lượng DeepSets, Langevin | 18,3 | 37,7 | 46,0 | 50,9 | 54,4 | 0,426 |
| **+ năng lượng CfC, một lượt** | **18,4** | **38,3** | **46,7** | **51,2** | 54,4 | **0,432** |
| + năng lượng CfC, Langevin | 17,9 | 36,4 | 45,0 | 50,1 | 54,4 | 0,418 |

Tập `novel` (1.644 định lý của 60 tệp bị giấu hẳn):

| Phương pháp | R@1 | R@5 | R@10 | R@16 | R@32 | MRR |
|---|---|---|---|---|---|---|
| TF-IDF | 4,3 | 9,1 | 12,1 | 14,4 | 18,6 | 0,101 |
| Bộ truy xuất dày | 7,2 | 17,8 | 24,0 | 28,5 | 36,0 | 0,176 |
| + năng lượng DeepSets, một lượt | 9,5 | 22,3 | 27,8 | 30,8 | 32,8 | 0,221 |
| + năng lượng CfC, một lượt | 9,3 | 22,4 | 27,7 | 30,8 | 32,8 | 0,217 |
| + năng lượng CfC, Langevin | 8,5 | 21,2 | 26,2 | 29,6 | 32,8 | 0,205 |

Nhận xét:
- Khâu năng lượng cải thiện rõ phần đầu bảng (R@1–R@16) ở cả hai tập.
- R@32 sau khi xếp lại thấp hơn bộ truy xuất dày một mình (54,4 so với 56,2), vì danh sách 32 ứng viên trộn đều hai nguồn mà nguồn từ khoá yếu hơn. Lần sau nên lấy nhiều ứng viên dày hơn.
- CfC và DeepSets ngang nhau. Chỉnh Langevin trên tập kiểm định (32 cấu hình: bước, nhiễu, khởi tạo, cách xếp) không cấu hình nào vượt một lượt chấm (MRR 0,349 so với 0,350).
- Từ 2.373 định lý `novel`, 1.644 còn tiền đề nằm ngoài các tệp bị giấu; những định lý chỉ dùng bổ đề trong chính tệp của nó không tính được.

### 5.2 Phác thảo tactic

| Tập | Đoán đúng tactic đầu | Luôn đoán tactic phổ biến nhất | F1 tập tactic | F1 của 3 tactic phổ biến nhất |
|---|---|---|---|---|
| random | 35,1% | 26,3% | 0,43 | 0,39 |
| novel | 25,9% | 29,7% | 0,35 | 0,38 |

Trên tệp quen thuộc thì hơn cách đoán đơn giản; trên tệp hoàn toàn mới thì **thua** cách đoán đơn giản. Phần này còn yếu.

### 5.3 Bài chưa có lời giải: 33 `proof_wanted` của Mathlib tháng 2/2026

Mô hình chỉ thấy kho tháng 2. So với Mathlib hôm nay (kho truy xuất nhanh), 7 bài đã được chứng minh:

| Bài | Bổ đề mà chứng minh sau này dùng | Hạng trong gợi ý |
|---|---|---|
| `Matrix.det_map'` | `Matrix.det_map` | **1** |
| `Matrix.trace_map'` | `Matrix.trace_map` | 25 với kho tháng 2, **3** với kho hiện tại (từ khoá TF-IDF đặt nó hạng 1) |
| `EReal.recENNReal_neg_coe_ennreal` | `EReal.coe_ennreal_pos`, `EReal.toENNReal_coe`, `EReal.neg_lt_zero`, `not_le` | 12 và 70; hai bổ đề kia ngoài 100 |
| `CartanMatrix.E₆_det`, `E₇_det`, `E₈_det` | `CartanMatrix.E_six_eq`… (tạo ra sau tháng 2) | không thể có trong kho tháng 2 |
| `Manifold.IsSmoothEmbedding.contMDiff` | `Manifold.IsImmersion.contMDiff` (tạo ra sau tháng 2; chú thích Mathlib ghi "once proven") | không thể có |

Ngoài ra, chú thích của Mathlib gợi ý hướng giải cho 4 bài. Chỉ 1 gợi ý lọt vào bảng: `has_limits_of_finite_and_cofiltered` đứng hạng 29 cho `hasCountableLimits_of_hasFiniteLimits_and_hasSequentialLimits`.
Với bài `IsNonarchimedeanLocalField.isAdicComplete`, kho truy xuất nhanh báo đã có một instance tương ứng trong Mathlib hiện tại (`Mathlib.NumberTheory.LocalField.Basic`, dòng 177).

Các bài mở thật sự (đồ thị Conway 99, giả thuyết Poincaré nhiều chiều, công thức Chudnovsky, mặt cầu lạ 7 chiều…) nhận được gợi ý nằm đúng lĩnh vực (ví dụ `nonempty_of_chartedSpace`, `Homeomorph.compactSpace` cho Poincaré 3 chiều) nhưng ở mức bổ đề cơ bản; không có dấu hiệu nào cho thấy đó là hướng giải thật. Toàn bộ gợi ý ở `runs/proof_wanted_suggestions_current.json` và `runs/proof_wanted_suggestions_feb.json`.

## 5.4 Kiểm tra bằng Lean

Môi trường: Lean 4.28.0 và Mathlib v4.28.0 (16/2/2026) với đồ dựng sẵn. Bản Mathlib khớp kho truy xuất nhanh (`e15f7cd`, 29/12/2026) không tải được đồ dựng sẵn: máy chủ đồ dựng mới bị chặn mạng, máy chủ cũ không còn bản đó.

Cách thử (`lean_check.py`): với mỗi định lý bị giấu, mục tiêu là đúng kiểu của nó trong Mathlib (`type_of% @Tên`), chính định lý đó bị gỡ khỏi `simp`. Lean được thử lần lượt `simp [tiền đề]`, `simp_all [tiền đề]`, `exact tiền đề`, `apply tiền đề; simp_all`, chỉ với 8 tiền đề do mỗi cách gợi ý (giới hạn 100.000 heartbeat mỗi bài). 150 định lý mỗi tập, chọn ngẫu nhiên. Ở phép thử này bộ suy luận tìm trong cả kho tháng 2 (chỉ bỏ chính định lý đang thử), nên với tập `novel` nó lỏng hơn bảng 5.1.

| Tiền đề đưa cho Lean | `random` (150) | `novel` (150) |
|---|---|---|
| không có | 3 | 3 |
| TF-IDF top 8 | 17 | 23 |
| bộ truy xuất dày top 8 | 22 | 24 |
| **bộ suy luận (năng lượng CfC) top 8** | **24** | **28** |
| tiền đề thật của chứng minh (giới hạn trên) | 31 | 44 |

Bộ suy luận đứng đầu trong các cách tự động, nhưng mẫu nhỏ nên chênh lệch với bộ truy xuất dày (2 đến 4 bài) chưa chắc có ý nghĩa thống kê. Kịch bản tactic rất đơn giản; một bộ chứng minh mạnh hơn (aesop, Duper như LeanHammer) sẽ chứng minh được nhiều hơn với cùng tiền đề.

Với 3 bài `proof_wanted` có phát biểu tự đủ (`Matrix.det_map'`, `Matrix.trace_map'`, `CartanMatrix.E₆_det`), Lean không đóng được bằng các tiền đề gợi ý (`runs/lean_proof_wanted_attempts.lean`). Với `det_map'`, gợi ý số 1 `Matrix.det_map` đúng hướng nhưng cần một tương đương đại số (`AlgEquiv`), còn đầu vào chỉ là một đồng cấu. Lời giải mà người viết Mathlib tìm sau đó chính là dựng tương đương này bằng `AlgEquiv.ofBijective`: mô hình chỉ ra đúng mảnh chính nhưng chưa tạo được mảnh nối.

## 6. Nối với kho truy xuất nhanh và cập nhật theo Mathlib

- `suggest.py --db ../mathlib-db/data` dùng LMDB/Tantivy/mảng kề của `mathlib-db` để: tra phát biểu đã có (khớp cấu trúc, rồi lọc lại để tránh khớp nhầm phần kết luận), lấy BM25, và vẽ luồng "bổ đề này cần bổ đề nào".
- `build_pool_from_db.py` dựng lại kho tiền đề từ Mathlib hiện tại trong khoảng 4 phút (210.100 định lý), nhúng bằng bộ mã hoá đã học, không cần huấn luyện lại.

## 7. Điều chưa làm được và hướng tiếp

1. Kiểm tra bằng Lean ở bản Mathlib hôm nay: cần mở mạng tới `cache.mathlib.org` (hoặc tự biên dịch Mathlib, nhiều giờ trên 4 nhân). Nên thử thêm aesop/Duper với cùng tiền đề.
2. Phần lỏng chưa chứng tỏ giá trị. Hai việc đáng thử: cho CfC đọc cả chuỗi tactic thật (thứ tự dùng bổ đề trong chứng minh), và cho Langevin chạy trên không gian liên tục của biểu diễn mục tiêu như Enso, thay vì trên biến chọn.
3. Danh sách ứng viên: lấy 48–64 ứng viên, ưu tiên nguồn dày, để không mất R@32.
4. Lấy thêm tiền đề ẩn (bổ đề `simp` tự tìm), như LeanHammer, để nhãn sát với điều chứng minh thật cần.
5. Mô hình không tạo được bổ đề mới. Với bài mở, nó chỉ gợi ý mảnh đã có; bổ đề trung gian vẫn là việc của người.

## 8. Tệp kết quả

`runs/summary_metrics.json`, `runs/main/retriever_results.json`, `runs/baselines.json`, `runs/energy/energy_results_{cfc,deepsets}.json`,
`runs/energy/langevin_tuning.json`, `runs/tactics/tactic_results.json`, `runs/proof_wanted_eval.json`, `runs/proof_wanted_eval_currentpool.json`, `runs/lean_check.json`, `runs/lean_proof_wanted_attempts.lean`.

## 9. Cập nhật 30/12/2026: so trực tiếp với LeanPremise (`lpbench/`)

Bộ gợi ý mới (MiniLM-L6 23 triệu tham số tinh chỉnh bằng đối chiếu có che + mẫu âm khó cùng tệp, rồi xếp lại bằng đồ thị dùng chung/phụ thuộc),
đo trên 271 định lý của chính tập thử LeanHammer, cùng ứng viên được phép dùng và cùng đầu vào với LeanPremise:
R@16 66,3 / R@32 73,2 (LeanPremise bài báo 67,7 / 78,6; bản mới nhất của họ 45,3 / 51,9); đủ hết tiền đề trong top 16: 51,3% so với 46,1%.
Lean (simp + aesop, không bộ chứng minh ngoài) chứng minh 59/271, LeanPremise bài báo 50, tiền đề thật 57. Chi tiết và giới hạn: `lpbench/README.md`.
