# energy-network

Ba công cụ AI cho Lean 4 / Mathlib, chạy offline trên CPU.

| Thư mục | Làm gì |
|---|---|
| [`mathlib-db/`](mathlib-db/README.md) | Toàn bộ Mathlib (393.427 khai báo) trong một kho truy xuất tốc độ cao: LMDB, Tantivy (Rust), đồ thị phụ thuộc mmap, vector ngữ nghĩa. Tìm theo tên, từ khoá, ký hiệu, cấu trúc, ngôn ngữ tự nhiên, suy ngược ghép mảnh. Có công cụ tự cập nhật theo Mathlib. |
| [`lean-liquid/`](lean-liquid/README.md) | Mạng nơ-ron lỏng (LTC/CfC + attention) 17 triệu tham số, huấn luyện từ đầu, rút gọn chứng minh Lean; mọi đầu ra được Lean kiểm tra. |
| [`lnn-reasoner/`](lnn-reasoner/README.md) | Bộ suy luận năng lượng dùng ô CfC: gợi ý tiền đề, luồng ghép mảnh và khung tactic cho bài chưa có lời giải. Kết quả trong [`REPORT.md`](lnn-reasoner/REPORT.md). So trực tiếp với LeanPremise trên tập thử của họ: [`lnn-reasoner/lpbench/`](lnn-reasoner/lpbench/README.md). |

`lnn-reasoner` dùng kho của `mathlib-db` (`--db ../mathlib-db/data`).

## Tệp lớn: Git LFS

Mã nguồn, kết quả, nhật ký và dữ liệu nhỏ (dưới 20 MB mỗi tệp) là tệp git thường.
Các tệp lớn (khoảng 2,3 GB) lưu bằng Git LFS; [`assets.tsv`](assets.tsv) ghi đường dẫn và SHA-256 của từng tệp.

```
git lfs install
git clone https://github.com/blacknull1999/energy-network     # tải cả tệp LFS
# hoặc clone nhẹ rồi chỉ lấy phần cần:
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/blacknull1999/energy-network
git lfs pull --include="mathlib-db/pack/*"                     # chỉ kho Mathlib
git lfs pull --exclude="lean-liquid/ckpt/*"                    # mọi thứ trừ checkpoint
python3 scripts/fetch_assets.py --check                        # kiểm tra SHA-256
cd mathlib-db && python tools/unpack.py pack                   # ghép 11 phần và giải nén -> mathlib-db/data/
```
Không có git-lfs: `python3 scripts/fetch_assets.py` tải từng tệp qua HTTPS và kiểm tra SHA-256.

| Tệp LFS | Cỡ |
|---|---|
| `mathlib-db/pack/mathlib-db-e15f7cd33649.tar.gz.part000` … `part010` | 11 phần, tổng 998 MB (kho dựng sẵn, Mathlib commit `e15f7cd`) |
| `lean-liquid/weights/liquid17m_full_rewrite.pt`, `liquid17m_line_edit.pt` | 34,5 MB mỗi tệp |
| `lnn-reasoner/lpbench/model/model.safetensors` | 87 MB (float32) |
| `lnn-reasoner/lpbench/model_fp16/model.safetensors` | 43 MB (float16) |
| `lnn-reasoner/lpbench/model_v2/model.safetensors` | 87 MB (bản v2, float32) |
| `lnn-reasoner/lpbench/model_v2_fp16/model.safetensors` | 43 MB (bản v2, float16) |
| `lnn-reasoner/lpbench/model_v2_fp8/model_fp8.safetensors` | 22 MB (bản v2, float8 e4m3) |
| `lnn-reasoner/runs/main/retriever.pt` | 60 MB |
| `lnn-reasoner/runs/main/pool_emb.pt` | 86 MB |
| `lnn-reasoner/data_current/pool_emb.pt` | 108 MB |
| `lean-liquid/ckpt/small_{p1,p2,diff}/last.pt` | 207 MB mỗi tệp (có trạng thái optimizer, để huấn luyện tiếp) |
| `mathlib-db/hf/MathlibGraph/` | 424 MB, bản sao dataset Hugging Face `MathNetwork/MathlibGraph` (Apache-2.0), revision `8c706461` |
| `third_party/mathlib4/mathlib4-v4.21.0-src.tar.gz` | 18 MB, mã nguồn Mathlib v4.21.0 (Apache-2.0), xem [README](third_party/mathlib4/README.md) |

Máy không có mạng: clone (có LFS) trên máy có mạng rồi chép cả thư mục sang.

## Không đưa lên repo, và cách lấy lại

- **Dữ liệu chứng minh của bên thứ ba trong `lean-liquid/data/`** (`raw.jsonl.gz`, `shorten_in.jsonl.gz`, `pairs_real.jsonl`, `test_*.jsonl`) và kết quả từng bài `lean-liquid/results/*.jsonl`:
  lấy từ goedel-workbook-lean427, DeepSeek-Prover-V2, Seed-Prover, Kimina-Prover và trang demo ProofOptimizer. Các nguồn này không ghi rõ giấy phép cho phép phân phối lại dữ liệu, nên repo chỉ có cách tải và dựng lại:
  `bash setup.sh && python3 collect.py && python3 make_splits.py`, rồi `shorten.py` cho `pairs_real.jsonl` (xem `lean-liquid/README.md`).
  Bảng tổng hợp kết quả (`results/summary*.txt`, `results_summary.json`) vẫn có trong repo.
- **Bản Mathlib đã biên dịch và các gói phụ thuộc** (batteries, aesop, …): bản trên máy dự án không đầy đủ, nên repo chỉ có mã nguồn Mathlib v4.21.0 (`third_party/mathlib4/`). `lean-liquid/setup.sh` tải Lean 4.21.0, bản Mathlib biên dịch sẵn và REPL.
- `mathlib-db/data/` (1,6 GB sau khi giải nén) và `lnn-reasoner/runs/energy/cands.pt` (bộ đệm tạm): dựng lại hoặc giải nén từ `mathlib-db/pack/`.

Nguồn và giấy phép của dữ liệu bên thứ ba: [`NOTICE.md`](NOTICE.md).
