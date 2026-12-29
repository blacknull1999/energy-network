# energy-network

Ba công cụ AI cho Lean 4 / Mathlib, chạy offline trên CPU.

| Thư mục | Làm gì |
|---|---|
| [`mathlib-db/`](mathlib-db/README.md) | Toàn bộ Mathlib (393.427 khai báo) trong một kho truy xuất tốc độ cao: LMDB, Tantivy (Rust), đồ thị phụ thuộc mmap, vector ngữ nghĩa. Tìm theo tên, từ khoá, ký hiệu, cấu trúc, ngôn ngữ tự nhiên, suy ngược ghép mảnh. Có công cụ tự cập nhật theo Mathlib. |
| [`lean-liquid/`](lean-liquid/README.md) | Mạng nơ-ron lỏng (LTC/CfC + attention) 17 triệu tham số, huấn luyện từ đầu, rút gọn chứng minh Lean; mọi đầu ra được Lean kiểm tra. |
| [`lnn-reasoner/`](lnn-reasoner/README.md) | Bộ suy luận năng lượng dùng ô CfC: gợi ý tiền đề, luồng ghép mảnh và khung tactic cho bài chưa có lời giải. Kết quả trong [`REPORT.md`](lnn-reasoner/REPORT.md). |

`lnn-reasoner` dùng kho của `mathlib-db` (`--db ../mathlib-db/data`).

## Tệp lớn: tải từ GitHub Release

Mã nguồn, cấu hình, kết quả, nhật ký và dữ liệu nhỏ (dưới 20 MB mỗi tệp) nằm thẳng trong git.
Các tệp lớn nằm trên Release [`v0.1.0`](https://github.com/blacknull1999/energy-network/releases/tag/v0.1.0),
không dùng Git LFS, để clone nhẹ và không tốn hạn mức băng thông LFS.
[`assets.tsv`](assets.tsv) ghi tên từng tệp, đường dẫn đích và SHA-256.

```
python3 scripts/fetch_assets.py              # tải tất cả về đúng chỗ, kiểm tra SHA-256 (khoảng 1,9 GB)
python3 scripts/fetch_assets.py --no-ckpt    # bỏ checkpoint huấn luyện (còn khoảng 1,3 GB)
python3 scripts/fetch_assets.py mathlib-db   # chỉ kho Mathlib
cd mathlib-db && python tools/unpack.py pack # ghép 11 phần và giải nén -> mathlib-db/data/
```

| Tệp trên Release | Đặt vào | Cỡ |
|---|---|---|
| `mathlib-db-e15f7cd33649.tar.gz.part000` … `part010` | `mathlib-db/pack/` | 11 phần, tổng 998 MB (kho dựng sẵn, Mathlib commit `e15f7cd`) |
| `liquid17m_full_rewrite.pt`, `liquid17m_line_edit.pt` | `lean-liquid/weights/` | 34,5 MB mỗi tệp |
| `lnnr_retriever.pt` | `lnn-reasoner/runs/main/retriever.pt` | 60 MB |
| `lnnr_pool_emb_feb.pt` | `lnn-reasoner/runs/main/pool_emb.pt` | 86 MB |
| `lnnr_pool_emb_current.pt` | `lnn-reasoner/data_current/pool_emb.pt` | 108 MB |
| `lean-liquid_ckpt_small_{p1,p2,diff}_last.pt` | `lean-liquid/ckpt/small_*/last.pt` | 207 MB mỗi tệp (có trạng thái optimizer, để huấn luyện tiếp) |

Máy không có mạng: tải các tệp trên trang Release bằng máy khác, chép vào `downloads/`, rồi chạy
`python3 scripts/fetch_assets.py --from downloads`.

## Không đưa lên repo, và cách lấy lại

- **Dữ liệu chứng minh của bên thứ ba trong `lean-liquid/data/`** (`raw.jsonl.gz`, `shorten_in.jsonl.gz`, `pairs_real.jsonl`, `test_*.jsonl`) và kết quả từng bài `lean-liquid/results/*.jsonl`:
  lấy từ goedel-workbook-lean427, DeepSeek-Prover-V2, Seed-Prover, Kimina-Prover và trang demo ProofOptimizer. Các nguồn này không ghi rõ giấy phép cho phép phân phối lại dữ liệu, nên repo chỉ có cách tải và dựng lại:
  `bash setup.sh && python3 collect.py && python3 make_splits.py`, rồi `shorten.py` cho `pairs_real.jsonl` (xem `lean-liquid/README.md`).
  Bảng tổng hợp kết quả (`results/summary*.txt`, `results_summary.json`) vẫn có trong repo.
- **MathlibGraph** (`mathlib-db/hf/MathlibGraph/`, 424 MB, Apache-2.0): tải lại bằng `python3 mathlib-db/hf/fetch_mathlibgraph.py`. Chỉ cần khi dựng lại kho từ đầu; bản dựng sẵn trên Release đã chứa các cạnh phụ thuộc từ dataset này.
- **Mathlib, Lean, REPL** (`lean-liquid/mathlib-project/`): `lean-liquid/setup.sh` cài Lean 4.21.0, Mathlib v4.21.0 (bộ đệm dựng sẵn) và REPL.
- `mathlib-db/data/` (1,6 GB sau khi giải nén) và `lnn-reasoner/runs/energy/cands.pt` (bộ đệm tạm): dựng lại hoặc giải nén từ Release.

Nguồn và giấy phép của dữ liệu bên thứ ba: [`NOTICE.md`](NOTICE.md).
