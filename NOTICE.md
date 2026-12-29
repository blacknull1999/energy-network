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

Dữ liệu không được phân phối lại vì nguồn không ghi rõ giấy phép cho phép, chỉ có script tải về
(`lean-liquid/setup.sh`, `collect.py`, `make_splits.py`):

- [mike1729/goedel-workbook-lean427](https://github.com/mike1729/goedel-workbook-lean427): chứng minh DeepSeek-Prover-V1.5 cho Lean Workbook
- [deepseek-ai/DeepSeek-Prover-V2](https://github.com/deepseek-ai/DeepSeek-Prover-V2): lời giải miniF2F
- [ByteDance-Seed/Seed-Prover](https://github.com/ByteDance-Seed/Seed-Prover): chứng minh IMO
- [MoonshotAI/Kimina-Prover-Preview](https://github.com/MoonshotAI/Kimina-Prover-Preview): lời giải miniF2F test
- [Goedel-LM/Goedel-Prover-V2](https://github.com/Goedel-LM/Goedel-Prover-V2)
- [proof-optimizer/proof-optimizer.github.io](https://github.com/proof-optimizer/proof-optimizer.github.io): bộ kiểm tra demo ProofOptimizer (Gu và cs., arXiv 2510.15700)
