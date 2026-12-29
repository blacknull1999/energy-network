# Cách đẩy lnn-reasoner lên GitHub

> Đã đẩy lên repo energy-network: các tệp lớn nằm trong Git LFS (không dùng Release). Xem README.md ở gốc repo.

Thư mục này đã sẵn sàng làm một repo (hoặc thư mục con `lnn-reasoner/` trong repo chung).

## Đưa thẳng vào git (tổng khoảng 15 MB)

- mã: `lnnr/`, `*.py`, `sync.sh`, `README.md`, `REPORT.md`, `SHIPPING.md`, `requirements.txt`, `.gitignore`
- kết quả: `runs/*.json`, `runs/*/*.json`, `runs/baselines.json`, các tệp `*.log`
- mô hình nhỏ: `runs/energy/energy_cfc.pt` (3,8 MB), `runs/energy/energy_deepsets.pt`, `runs/tactics/tactic_decoder.pt` (2,8 MB), `runs/tactics/tactics.json`
- từ vựng và chia tập: `runs/main/vocab.json`, `runs/main/split.npy` (3 MB), `runs/main/excluded_pids.npy`, `runs/main/held_modules.json`
- dữ liệu nhỏ: `data/blacklist.json`, `data/proof_wanted_hints.json`, `data/pp_edges.npy`, `data_current/pool_meta.json`

## Tệp lớn: nên đính vào GitHub Release (hoặc Git LFS)

| Tệp | Cỡ | Ghi chú |
|---|---|---|
| `runs/main/retriever.pt` | 60 MB | trọng số bộ truy xuất, bắt buộc để chạy |
| `runs/main/pool_emb.pt` | 86 MB | vector của kho tháng 2; dựng lại được trong vài phút từ `retriever.pt` |
| `data_current/pool_emb.pt` | 108 MB | vượt giới hạn 100 MB/tệp của git thường: chỉ đưa lên Release/LFS, hoặc dựng lại bằng `build_pool_from_db.py` |
| `data/pool.parquet`, `data/theorems.parquet`, `data_current/pool.parquet`, `statements.parquet` | 12–16 MB mỗi tệp | đưa được vào git thường; dựng lại được bằng `extract_statements.py` + `prep_data.py` |
| `runs/main/keyword/*`, `data_current/keyword/*` | 17–19 MB | chỉ mục TF-IDF, dựng lại tự động khi thiếu |

Không đẩy: `runs/energy/cands.pt` (80 MB, bộ đệm tạm, tự tạo lại), `__pycache__/`.

Gợi ý: commit phần "đưa thẳng vào git" cùng các tệp parquet; tạo một Release (ví dụ `lnn-reasoner-v1`) và
đính `retriever.pt`, hai tệp `pool_emb.pt` làm asset. Người dùng tải về đúng đường dẫn như trên là chạy được.

## Phụ thuộc vào thư mục khác của dự án

- `../mathlib-db/` (kho truy xuất nhanh) cho `--db`, `build_pool_from_db.py`, `eval_later_proved.py`.
- `../mathlib-db/hf/MathlibGraph/` cho `prep_data.py` (hoặc tải lại `MathNetwork/MathlibGraph` từ Hugging Face).
- Mã nguồn Mathlib (`git clone` mathlib4 rồi `git checkout 534cf0b8f5267c3f20bf52f932ad5f9834187c35`) cho `extract_statements.py` và `proof_wanted_hints.py`.
