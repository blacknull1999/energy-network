# Mathlib v4.21.0 (mã nguồn)

- Nguồn: [leanprover-community/mathlib4](https://github.com/leanprover-community/mathlib4), tag `v4.21.0`, commit `308445d7985027f538e281e18df29ca16ede2ba3` (30/6/2025). Giấy phép Apache-2.0 (`LICENSE`, cũng có trong tệp nén).
- `mathlib4-v4.21.0-src.tar.gz` (17938263 byte, SHA-256 `96a450b42b767f7f80925567018287aa9090cccbbb4229eebfeb3c0bee78983f`): toàn bộ mã nguồn (6.667 tệp `.lean`, đủ mọi tệp mà `Mathlib.lean` import), không có lịch sử git và không có tệp đã biên dịch.
- Đây là bản Mathlib mà `lean-liquid` dùng để kiểm tra chứng minh (Lean 4.21.0). `lakefile.toml`, `lean-toolchain`, `MathlibProject.lean` là dự án Lean nhỏ đã dùng nó.

Chưa có trong repo: bản đã biên dịch (`.olean`) và các gói phụ thuộc (batteries, aesop, Qq, plausible, proofwidgets, importGraph, LeanSearchClient, Cli).
Bản trên máy dự án chỉ biên dịch được 615 tệp và thiếu các gói này, nên không dùng được.
Để có bản chạy được: `bash lean-liquid/setup.sh` trên máy có mạng (`lake exe cache get` tải bản biên dịch sẵn), rồi chép thư mục sang máy không có mạng.

Giải nén: `tar -xzf mathlib4-v4.21.0-src.tar.gz` tạo thư mục `mathlib/`.
