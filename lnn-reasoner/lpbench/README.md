# lpbench: bộ gợi ý tiền đề mới, so trực tiếp với LeanPremise (30/12/2026)

## Kết quả trên cùng một bộ đo

Bộ đo: 271 định lý trong tập thử của LeanHammer/LeanPremise (`hanwenzhu/leandojo_data_hammer`, `test.json`, có ít nhất một tiền đề).
Mỗi định lý chỉ được xếp hạng trong các tiền đề nó được phép dùng (import bắc cầu + khai báo trước nó trong cùng tệp, theo kho LeanPremise v4.28),
giao với kho định lý của mình (bỏ 100 bổ đề dùng nhiều nhất và danh sách đen 479 bổ đề logic của LeanHammer), trung bình khoảng 30.000 ứng viên.
Tiền đề đúng = định lý được nêu tên trong chứng minh (MathlibGraph, Mathlib 2/2026), trung bình 2,7 mỗi bài. Hai bên nhận cùng đầu vào:
trạng thái gốc dựng từ khai báo v4.28 của chính LeanPremise (định dạng tắt ký hiệu, tên đầy đủ).

| Bộ gợi ý | Tham số | R@1 | R@5 | R@10 | R@16 | R@32 | R@64 | Đủ hết @16 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| LeanPremise mới nhất (`l3lab/...-ne2`, v4.28) | 82 tr. | 16,1 | 32,6 | 39,3 | 45,3 | 51,9 | 58,2 | 33,2 | 0,354 |
| **LeanPremise trong bài báo** (`hanwenzhu/...-ne2`, v4.20) | 82 tr. | **20,6** | 43,2 | 57,7 | **67,7** | **78,6** | **87,0** | 46,1 | **0,491** |
| Mình: mã hoá kép MiniLM-L6 tinh chỉnh | 23 tr. | 18,6 | 40,3 | 52,8 | 60,4 | 67,5 | 75,9 | 42,8 | 0,437 |
| **Mình: + xếp lại bằng đồ thị** | 23 tr. | 16,2 | **44,1** | **57,9** | 66,3 | 73,2 | 79,6 | **51,3** | 0,432 |

Kiểm tra bằng Lean 4.28 + Mathlib v4.28 (mục tiêu là đúng kiểu của định lý, chính nó bị gỡ khỏi `simp`;
thử `simp`/`simp_all` với 16 gợi ý đầu, rồi `aesop` với 32 gợi ý đầu làm luật `apply`, 200.000 heartbeat; không có Zipperposition/Duper):

| Tiền đề đưa cho Lean | Chứng minh được (/271) |
|---|---|
| không có | 25 (9,2%) |
| LeanPremise mới nhất | 49 (18,1%) |
| LeanPremise trong bài báo | 50 (18,5%) |
| mình, chỉ vector | 53 (19,6%) |
| **mình, + đồ thị** | **59 (21,8%)** |
| tiền đề thật của chứng minh | 57 (21,0%) |
| gộp mình + LeanPremise bài báo | 70 (25,8%) |

Mình hơn LeanPremise bài báo 20 bài, thua 11 bài (kiểm định McNemar p = 0,15: chưa đủ để gọi là chắc chắn hơn).

## Kiến trúc (vì sao chọn)

1. Mã hoá kép khởi tạo từ `sentence-transformers/all-MiniLM-L6-v2` (cùng nền với LeanPremise bản nhỏ): mọi bài 2025–2026 mạnh nhất (LeanPremise, DAPS) đều khởi tạo từ mô hình câu có sẵn; huấn luyện từ đầu (bản 15 triệu tham số cũ) kém xa.
2. Hàm mất đối chiếu có che (LeanPremise): tiền đề đúng khác không bị coi là mẫu âm; nhiệt độ 0,05.
3. Mẫu âm khó theo cấu trúc (ý của DAPS): mỗi truy vấn thêm 2 tiền đề cùng tệp với một tiền đề đúng hoặc cùng tệp với chính định lý.
4. Văn bản đặt kết luận trước giả thiết để cắt ở 128 token vẫn giữ mục tiêu.
5. Xếp lại bằng đồ thị (ý của DAPS và LeanGraphSearch): 100 ứng viên vector + 32 ứng viên từ khoá, cộng điểm "hay được dùng chung" và "phụ thuộc lẫn nhau" với các ứng viên điểm cao, và "cùng tệp". Trọng số chọn trên 293 định lý kiểm định của LeanHammer, không chạm tập thử. Bộ xếp lại học máy (gradient boosting) làm kém đi nên không dùng.
6. Lớp năng lượng CfC/Langevin của `lnn-reasoner` không dùng ở đây: lần trước nó ngang bản không lỏng, và nó gắn với vector của bộ truy xuất cũ.

Huấn luyện: 121.870 định lý (bỏ toàn bộ 771 định lý thử/kiểm định của LeanHammer), 6.229 bước lô 32, khoảng 5,5 giờ trên 3 nhân CPU (chưa trọn 2 vòng dữ liệu). LeanPremise lớn: 5,8 triệu cặp, 6,5 ngày GPU A6000.

## Điều cần biết khi đọc số

- Con số tuyệt đối khác bài báo (họ báo R@16 63,5 / R@32 72,7) vì định nghĩa tiền đề đúng khác: họ tính cả tiền đề ẩn trong `simp`, định nghĩa và bổ đề phổ biến; ở đây chỉ định lý được nêu tên, bỏ 100 bổ đề phổ biến nhất. So sánh giữa các dòng là công bằng (cùng ứng viên, cùng nhãn, cùng đầu vào); nhãn này gần với cách mình huấn luyện hơn cách họ huấn luyện.
- Bản LeanPremise v4.28 mới hơn nhưng kém hơn nhiều trên bộ này; chưa rõ vì sao (có thể đổi định dạng truy vấn).
- Bản bài báo (v4.20): giả định tập thử `test.json` đúng là tập họ giữ lại khi huấn luyện; không kiểm chứng được.
- Mẫu 271 bài nhỏ; chênh lệch Lean 59 so với 50 chưa có ý nghĩa thống kê.

## Tệp

- `model/`: bộ mã hoá đã huấn luyện (MiniLM-L6), float32, 87 MB; mọi con số ở trên đo bằng bản này.
- `model_fp16/`: cùng mô hình lưu float16, 43 MB (vector lệch dưới 1e-6 theo cosin so với float32). Nạp: `AutoModel.from_pretrained('model_fp16', dtype=torch.float32)`.
- Hai tệp `model.safetensors` lưu bằng Git LFS.
- `results/`: mọi con số (`lp420.json`, `lp428.json`, `ours_final_rerank_results.json`, `graph_fusion.json`, `hammer_*.json`, `hammer_proved_sets.json`, nhật ký huấn luyện).
- Mã: `lpcorpus.py` (dựng lại kho LeanPremise đúng thứ tự vector của họ), `build_bench.py`, `eval_lp.py`, `eval_lp420.py`, `embed_lp420*.py`, `prep_train.py`, `train_enc.py`, `rerank3.py`, `lean_hammer.py`.

Dữ liệu tải từ Hugging Face: `hanwenzhu/leandojo_data_hammer`, `l3lab/lean-premises` (nhánh v4.28.0), `hanwenzhu/all-distilroberta-v1-lr2e-4-bs256-nneg3-ml-ne2` (nhánh v4.20.0), `l3lab/all-distilroberta-v1-lr2e-4-bs256-nneg3-ml-ne2` (v4.28.0), `sentence-transformers/all-MiniLM-L6-v2`.

## Bản v2 (1/1/2027): huấn luyện lại theo cách tinyasr trên dữ liệu Mathlib mới

- Dữ liệu: 419.994 trạng thái chứng minh (mathlib-initiative `mathlib-tactics`, Apache-2.0, Mathlib `58f6e1a` ngày 18/12/2026; tiền đề = hằng số dùng trong phần chứng minh của trạng thái đó, giao với kho định lý) + 127.870 phát biểu gốc = 547.864 mẫu. Giữ riêng 771 định lý thử/kiểm định của LeanHammer (định vị theo dòng trong mã nguồn, 81 tệp không định vị được thì bỏ cả tệp).
- Cách học (theo tinyasr): bf16 trên nhân AMX (nhanh 1,5 lần float32), lô 64 xếp theo độ dài, khởi động 300 bước rồi giảm tuyến tính về 1% ở cuối, lấy trung bình 3 checkpoint cuối (7.000, 8.000, 8.512). Khởi tạo từ bản v1. 8.512 bước, khoảng 12,5 giờ trên 4 nhân.
- Burn (Rust) đã đo: ndarray 226 GFLOP/s so với PyTorch float32 560 và bf16 3.200 GFLOP/s; `burn-cpu` không biên dịch được (thiếu LLVM), nên giữ PyTorch.

| Trên 271 bài thử | R@1 | R@5 | R@10 | R@16 | R@32 | R@64 | Đủ hết @16 | MRR | Lean (/271) |
|---|---|---|---|---|---|---|---|---|---|
| LeanPremise bài báo | 20,6 | 43,2 | 57,7 | **67,7** | **78,6** | **87,0** | 46,1 | **0,491** | 50 |
| v1 + đồ thị | 16,2 | 44,1 | 57,9 | 66,3 | 73,2 | 79,6 | **51,3** | 0,432 | **59** |
| v2, chỉ vector | **21,9** | 42,1 | 55,0 | 62,2 | 69,8 | 77,2 | 46,9 | 0,464 | 56 |
| v2 + đồ thị | 20,7 | **45,7** | **58,8** | 65,3 | 74,2 | 80,6 | 49,1 | 0,484 | **59** |

Trên 293 bài kiểm định (dùng để chọn trọng số), v2 + đồ thị đạt R@16 69,8 / R@32 77,0, so với v1 + đồ thị 67,0 / 76,7. Lean: v2 + đồ thị hơn LeanPremise 19 bài, thua 10 (McNemar p = 0,14); gộp hai bên 69. Mô hình: `model_v2/` (float32, 87 MB).

## v2 nén float16 và float8

| Bản | Thư mục | Dung lượng | top 1 | top 5 | top 16 | top 32 |
|---|---|---|---|---|---|---|
| float32 | `model_v2` | 91 MB | 20,7 | 45,7 | 65,3 | 74,2 |
| float16 | `model_v2_fp16` | 45 MB | 20,7 | 45,7 | 65,3 | 74,2 |
| float8 e4m3 | `model_v2_fp8` | 23 MB | 20,7 | 45,6 | 65,5 | 74,5 |
| float8 e5m2 (không lưu) | | 23 MB | 21,2 | 46,4 | 65,0 | 73,9 |

Đo trên 271 bài thử, có xếp lại bằng đồ thị (`fuse_eval.py`). float8 lưu mỗi hàng trọng số một hệ số tỉ lệ; bias và LayerNorm giữ float16 (`quant_fp8.py`). Nạp bằng `load_fp8.py` rồi chạy ở float16.

Tốc độ mã hoá (4 nhân CPU, mỗi bài khi chạy lô 256): float16 2,1 ms, bf16 2,6 ms, float32 6,6 ms, float8 chạy thẳng bằng `torch._scaled_mm` 6,9 ms. CPU này không có phần cứng float8, nên float8 chỉ có lợi khi lưu trữ (`fp8_speed.py`). Số liệu đầy đủ: `results/v2_fp16.json`, `results/v2_fp8.json`.
