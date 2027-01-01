# Nguồn dữ liệu và giấy phép bên thứ ba

Dữ liệu được phân phối lại trong repo này (một phần qua Git LFS):

| Dữ liệu | Có trong | Nguồn | Giấy phép |
|---|---|---|---|
| Phát biểu, docstring, mã nguồn chứng minh, đồ thị phụ thuộc suy từ mã nguồn | `mathlib-db/pack`, `lnn-reasoner/*.parquet`, `lnn-reasoner/runs/*.json` | [Mathlib](https://github.com/leanprover-community/mathlib4) (commit `e15f7cd` và `534cf0b`) | Apache-2.0 |
| Cạnh phụ thuộc chính xác, số liệu đồ thị, `tactic_usage` | `mathlib-db/pack`, `lnn-reasoner/data/` | Hugging Face `MathNetwork/MathlibGraph`, revision `8c706461` (bài "The Network Structure of Mathlib") | Apache-2.0 |
| Mã nguồn Mathlib v4.21.0 | `third_party/mathlib4/` | [Mathlib](https://github.com/leanprover-community/mathlib4), commit `308445d` | Apache-2.0 |
| Bản sao dataset MathlibGraph | `mathlib-db/hf/MathlibGraph/` | Hugging Face `MathNetwork/MathlibGraph` | Apache-2.0 |
| Vector ngữ nghĩa trong kho `mathlib-db` | `mathlib-db/pack` | sinh bằng model2vec `potion-retrieval-32M` và `BAAI/bge-small-en-v1.5` | MIT |

Mọi trọng số mô hình (`lean-liquid/weights`, checkpoint, `lnn-reasoner/runs`) được huấn luyện từ đầu trong dự án này.

Dữ liệu chứng minh của bên thứ ba trong `lean-liquid/data/` và `lean-liquid/results/*.jsonl` được đưa lên theo yêu cầu của chủ repo.
Các nguồn dưới đây không ghi rõ giấy phép cho dữ liệu này (kiểm tra ngày 29/12/2026), nên quyền thuộc về tác giả gốc; repo chỉ ghi nguồn:

- [mike1729/goedel-workbook-lean427](https://github.com/mike1729/goedel-workbook-lean427): 29.750 chứng minh DeepSeek-Prover-V1.5 cho Lean Workbook (`raw.jsonl.gz`, `shorten_in.jsonl.gz`, `pairs_real.jsonl`)
- [deepseek-ai/DeepSeek-Prover-V2](https://github.com/deepseek-ai/DeepSeek-Prover-V2): 438 lời giải miniF2F (giấy phép của repo chỉ nói về code và mô hình)
- [ByteDance-Seed/Seed-Prover](https://github.com/ByteDance-Seed/Seed-Prover): 115 chứng minh IMO
- [MoonshotAI/Kimina-Prover-Preview](https://github.com/MoonshotAI/Kimina-Prover-Preview): 197 lời giải miniF2F test (`test_extra.jsonl`)
- [Goedel-LM/Goedel-Prover-V2](https://github.com/Goedel-LM/Goedel-Prover-V2) và [proof-optimizer/proof-optimizer.github.io](https://github.com/proof-optimizer/proof-optimizer.github.io): 272 bài kiểm tra kèm chứng minh gốc và bản rút gọn của ProofOptimizer (Gu và cs., arXiv 2510.15700) (`test_po.jsonl`, `test_minif2f.jsonl`, `test_putnam_imo.jsonl`, `results/*.jsonl`)

Script tải lại từ nguồn gốc: `lean-liquid/setup.sh`, `collect.py`, `make_splits.py`.
