# lnn-reasoner: gợi ý hướng chứng minh cho Lean/Mathlib bằng mạng nơ-ron lỏng (CfC) và tối ưu năng lượng

Đầu vào: một phát biểu Lean 4 (đã có lời giải trong Mathlib hay chưa).
Đầu ra:
- các bổ đề Mathlib nên dùng, xếp hạng theo năng lượng của chuỗi tiền đề;
- "luồng" ghép mảnh: thứ tự từ bổ đề nền tới bổ đề sát mục tiêu, và bổ đề nào dùng bổ đề nào;
- vài hướng thay thế (mỗi chuỗi Langevin có năng lượng thấp là một hướng);
- phác thảo tactic và khung chứng minh Lean (chưa được Lean kiểm tra);
- nếu phát biểu đã có sẵn trong Mathlib, tên định lý đó (tra trong kho truy xuất nhanh `mathlib-db`).

Chạy hoàn toàn offline trên CPU. Học cách làm từ repo Enso (JEPA + năng lượng + suy luận Langevin cho Sudoku),
thay Sudoku bằng việc chọn chuỗi tiền đề.

## Kiến trúc

| Khâu | Mô hình | Tham số | Ghi chú |
|---|---|---|---|
| 1. Truy xuất | bộ mã hoá kép: token Lean (tên đầy đủ, từng phần tên, từng mảnh snake_case) + 1 tầng Transformer + gộp chú ý + đặc trưng đồ thị (bậc vào/ra, PageRank, tầng DAG) | 15,0 triệu | InfoNCE nhiều dương tính (mọi tiền đề của một định lý cùng kéo về truy vấn), τ học được |
| 1b. Từ khoá | TF-IDF trên token Lean | – | dùng khi huấn luyện; lúc chạy có thêm BM25 (Tantivy) của `mathlib-db` |
| 2. Năng lượng chuỗi | ô CfC (Hasani và cs., Nature MI 2022) chạy qua 32 ứng viên theo thứ tự tầng DAG; thời gian trôi của mỗi bước = mức chọn m_i × khoảng cách tầng, nên ứng viên không được chọn gần như không làm đổi trạng thái | 0,94 triệu | E(m) = −Σ m_i r_i(m) + ‖P(h_K) − g‖² (số hạng JEPA như Enso) + (Σm − n̂)²/K |
| 2b. Đối chứng | cùng khâu 2 nhưng thay CfC bằng DeepSets (không có động lực thời gian) | 0,9 triệu | để đo xem phần "lỏng" có đóng góp không |
| 3. Phác thảo tactic | bộ giải mã CfC sinh chuỗi tactic từ mục tiêu + tóm tắt tiền đề đã chọn | 0,70 triệu | học từ `tactic_usage.ndjson` |

Huấn luyện khâu 2: nhãn thật (tập tiền đề của chứng minh) phải có năng lượng thấp hơn 4 tập bị làm hỏng
(bỏ một tiền đề đúng, thêm 1–2 tiền đề sai), cộng BCE cho từng ứng viên trong nhiều ngữ cảnh chọn khác nhau.
16.000 định lý được giấu khỏi khâu 1 để khâu 2 học trên danh sách ứng viên "chưa từng thấy", tránh học vẹt.

Suy luận: một lượt chấm của mô hình năng lượng cho bảng xếp hạng chính; Langevin
(z ← z − η∇E + nhiễu giảm dần, 8 chuỗi, 30 bước, khởi tạo từ lượt chấm) cho các hướng thay thế.

## Dữ liệu

- Phát biểu: trích từ mã nguồn Mathlib commit `534cf0b8f5267c3f20bf52f932ad5f9834187c35` (2/2/2026) bằng `extract_statements.py` (219.201 khai báo, có 33 `proof_wanted`).
- Tiền đề: cạnh `is_explicit` của MathlibGraph (cùng commit), chỉ lấy định lý; bỏ bổ đề nội bộ, instance, các bổ đề của `Mathlib.Meta/Tactic` và 100 bổ đề dùng nhiều nhất (giống danh sách đen của LeanHammer).
  Kết quả: 168.811 tiền đề, 128.736 định lý có ít nhất một tiền đề (trung bình 3,0).
- Chia tập: `random` 2.000 định lý; `novel` = mọi định lý của 60 tệp nguồn bị giấu hẳn (2.373 định lý; tiền đề nằm trong các tệp đó cũng bị gỡ khỏi kho); `val` 1.000; `stage2` 16.000.
- Kho hiện tại: `build_pool_from_db.py` dựng lại kho tiền đề từ `mathlib-db` (Mathlib commit `e15f7cd`, 29/12/2026): 210.100 định lý, 50.190 cái mới so với tháng 2, mất khoảng 4 phút, không cần huấn luyện lại.

## Cách dùng

```
pip install -r requirements.txt                     # torch, numpy, pandas, pyarrow, scipy, scikit-learn
# tuỳ chọn, để dùng kho truy xuất nhanh: pip install -r ../mathlib-db/tools/requirements.txt

# một phát biểu, với kho tháng 2
python3 -I suggest.py --stmt "{G : Type*} [Group G] (a b : G) : (a * b)⁻¹ = b⁻¹ * a⁻¹"
# với Mathlib hiện tại và kho truy xuất nhanh (tra trùng khớp, BM25, luồng phụ thuộc)
python3 -I suggest.py --pool data_current --db ../mathlib-db/data --stmt "..." --name Ten.dinh_ly
# chạy trên mọi proof_wanted
python3 -I suggest.py --proof-wanted --pool data_current --db ../mathlib-db/data --out out.json
```
Mỗi lần gợi ý mất khoảng 1 giây trên 4 nhân CPU (nạp mô hình 1,4 giây).

## Cập nhật khi Mathlib thay đổi

```
python ../mathlib-db/tools/update.py          # kho truy xuất nhanh tự cập nhật
python3 -I build_pool_from_db.py ../mathlib-db/data data runs/main data_current
```
Định lý mới được nhúng bằng bộ mã hoá đã học (dựa trên chữ), nên dùng được ngay.
Muốn mô hình học thêm từ các chứng minh mới thì chạy lại các bước huấn luyện bên dưới.

## Huấn luyện lại từ đầu (CPU, khoảng 3 giờ)

```
python3 -I extract_statements.py <mathlib4> statements.parquet
python3 -I prep_data.py ../mathlib-db/hf/MathlibGraph statements.parquet data
python3 -I train_retriever.py data runs/main 110                     # 110 phút
MAX_STEPS=1500 python3 -I train_energy.py data runs/main runs/energy 600 1   # CfC
MAX_STEPS=1500 python3 -I train_energy.py data runs/main runs/energy 600 0   # đối chứng DeepSets
python3 -I train_tactics.py data runs/main runs/tactics 30
python3 -I baselines.py data runs/main runs/baselines.json
python3 -I tune_langevin.py data runs/main runs/energy runs/energy/langevin_tuning.json
python3 -I proof_wanted_hints.py <mathlib4> statements.parquet data/proof_wanted_hints.json
python3 -I eval_later_proved.py ../mathlib-db/data runs/proof_wanted_eval.json
# kiểm tra bằng Lean (cần Lean 4.28 + Mathlib v4.28.0 có đồ dựng sẵn ở <mathlib4>, lake trong PATH)
python3 -I lean_check.py <mathlib4> runs/lean_check.json 150 8
```

## Kết quả

Xem `REPORT.md` (báo cáo tiếng Việt đầy đủ) và các tệp `runs/*/…results*.json`, `runs/summary_metrics.json`.

## Bố cục

```
lnnr/            mã thư viện: tok (tách token Lean), data (chia tập), model (TextEncoder, CfCCell, ChainEnergy, TacticDecoder),
                 retrieval, sparse (TF-IDF, trộn danh sách), langevin, db (nối mathlib-db)
*.py             các bước dựng dữ liệu, huấn luyện, đánh giá, gợi ý
data/            dữ liệu đã dựng (tháng 2/2026)
data_current/    kho tiền đề từ Mathlib hiện tại
runs/            trọng số và kết quả
```
Gửi lên GitHub: xem `SHIPPING.md`.
