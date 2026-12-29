# mathlib-db: toàn bộ Mathlib trong một kho truy xuất tốc độ cao, chạy offline

Kho này chứa mọi khai báo của Mathlib (Lean 4): định lý, định nghĩa, instance, trường, constructor, phiên bản
`to_additive`/`to_dual` sinh tự động, và đồ thị phụ thuộc. Không cần cài Lean hay biên dịch Mathlib.

## Nguồn dữ liệu

| Nguồn | Lấy gì |
|---|---|
| Mã nguồn Mathlib từ GitHub (`leanprover-community/mathlib4`, commit ghi trong `meta`) | Tên, loại, phát biểu, docstring, mã nguồn cả chứng minh, `open`/`variable` đang hiệu lực, import, phụ thuộc suy từ mã nguồn |
| MathlibGraph trên Hugging Face (bài "The Network Structure of Mathlib", commit `534cf0b`, 2026-02-02) | 8,4 triệu cạnh phụ thuộc chính xác do elaborator Lean sinh ra, cộng 88 nghìn khai báo mà mã nguồn không ghi rõ (lemma `@[simps]`, instance tự đặt tên, Lean core/Std) |
| `docs/undergrad.yaml`, `docs/overview.yaml` của Mathlib | Tên gọi thông thường của khoảng 900 khái niệm/định lý, dùng làm bí danh khi tìm bằng ngôn ngữ tự nhiên |

Bảng `deps.how` / cạnh: 1 = suy từ mã nguồn, 2 = chính xác từ MathlibGraph, 3 = cả hai.

## Kiến trúc lưu trữ (chọn theo benchmark)

| Lớp | Dùng cho | Lý do chọn |
|---|---|---|
| **LMDB** `fast/kv.lmdb` | tên → id, id → bản ghi, bản ghi đầy đủ (mã nguồn, ngữ cảnh), tìm tiền tố tên | Đọc ngẫu nhiên nhanh nhất trong bảng benchmark của redb (1,59 triệu khoá/s, so với SQLite 370 nghìn); đo ở đây 4,8 µs/lần |
| **LMDB** `fast/struct.lmdb` | cây biểu thức của từng phát biểu, khoá băm dạng chuẩn, khoá khung kiểu cây phân biệt | Tra khoá O(1) |
| **Tantivy** (Rust) `fast/tantivy_*` | từ khoá BM25, chuỗi ký hiệu toán (3-gram), ngôn ngữ tự nhiên | Dẫn đầu Search Benchmark Game; đo ở đây 204 µs so với 711 µs của SQLite FTS5 |
| **Mảng kề CSR mmap** `deps_needs.csr`, `deps_uses.csr` | "X cần gì", "ai dùng X", bao đóng phụ thuộc | 0,7 µs/lần tra hàng xóm; bao đóng nhanh gấp 3 lần SQLite |
| **numpy** `nl_vec_*.npy` | vector ngữ nghĩa (model2vec potion-retrieval-32M, bge-small-en-v1.5) | Tìm theo nghĩa, chạy offline |

SQLite (`mathlib.db`) chỉ là bước trung gian khi dựng. Công cụ tra cứu không đọc nó, và `update.py` xoá nó khỏi `data/` sau khi dựng. Dùng `--keep-sqlite` nếu muốn giữ.

## Số đo (máy 4 nhân, gọi từ Python, trung vị)

| Truy vấn | Độ trễ |
|---|---|
| tên → id (LMDB) | 1,6 µs |
| tên → bản ghi (LMDB) | 8 µs |
| bản ghi đầy đủ + chứng minh | 21 µs |
| ai dùng X / X cần gì (mmap) | 0,7 µs / 1,4 µs |
| bao đóng phụ thuộc toàn phần | 0,5 ms |
| từ khoá BM25 (Tantivy) | 0,84 ms |
| chuỗi ký hiệu (Tantivy 3-gram) | 0,40 ms |
| cấu trúc: dạng chuẩn băm | 0,11 ms |
| cấu trúc: khớp mẫu | 0,18 ms |
| suy ngược ghép mảnh (`chain`) | 12 ms |
| ngôn ngữ tự nhiên (BM25 + bge + luật mẫu) | 13 ms |

Độ chính xác (`tools/eval_retrieval.py`, kết quả trong `tools/eval_results.json`):
- 281 tên định lý nổi tiếng từ `docs/100.yaml` và `docs/1000.yaml` (không dùng bí danh của chính bộ này): đúng ở hạng 1 với 100 câu, trong top 5 với 160 câu, trong top 10 với 188 câu.
- 25 phát biểu Lean gõ tay (có đổi tên biến, đảo vế, đảo giả thiết): 22 câu trúng ngay bằng băm dạng chuẩn, 23 câu đứng hạng 1.
- 8 bài cần ghép mảnh (ví dụ `Continuous (fun x => exp x + sin x)` → `Continuous.add` + `Real.continuous_exp` + `Real.continuous_sin`): ghép đúng 7 bài.
- 32 câu tiếng Anh tự viết: 22 câu hạng 1, 24 câu top 5. Luật câu→mẫu Lean được viết khi nhìn bộ này, nên con số này lạc quan.

Độ phủ: 273.979 khai báo viết trong mã nguồn (so với grep thô, khớp 99,9% số `theorem`/`lemma`), 14.159 bản `to_additive` và 5.252 bản `to_dual` sinh tự động, 11.585 trường/constructor, 88.363 khai báo chỉ có trong MathlibGraph. Tổng cộng 393.427 khai báo. Bài báo MathlibGraph đếm 308.129 khai báo Mathlib sau khi gộp.

## Cài đặt trên máy không có mạng

1. Chép cả thư mục `mathlib-db/` (gồm `tools/`, `pack/`, `wheels/` nếu có) sang máy.
2. Cài thư viện: `pip install --no-index --find-links wheels -r tools/requirements.txt`
   (máy khác hệ điều hành/phiên bản Python: tải sẵn wheel đúng nền tảng bằng `pip download -r tools/requirements.txt -d wheels` trên một máy có mạng).
3. Giải nén dữ liệu: `python tools/unpack.py pack` → tạo thư mục `data/`.
4. Thử: `python data/mathlib_search.py name add_comm`

## Cách dùng

```
cd data
python mathlib_search.py name Finset.sum_comm              # theo tên (chính xác, tiền tố, tên ngắn)
python mathlib_search.py text "continuous image compact"   # từ khoá
python mathlib_search.py stmt "∑ i ∈ Finset.range * = *"    # chuỗi ký hiệu, * = bất kỳ
python mathlib_search.py struct "a + b = b + a"             # theo cấu trúc / dạng chuẩn
python mathlib_search.py struct "2 + 3 = 3 + 2" --mode goal # định lý tổng quát áp dụng được cho mục tiêu cụ thể
python mathlib_search.py chain "(h : 0 < x) : 0 < Real.exp x * x"  # suy ngược: mul_pos + Real.exp_pos + giả thiết h
python mathlib_search.py ask "the square root of 2 is irrational"   # ngôn ngữ tự nhiên → định lý + luồng mảnh ghép
python mathlib_search.py show irrational_sqrt_two          # đầy đủ: phát biểu, docstring, chứng minh, ngữ cảnh
python mathlib_search.py needs IsCompact.image             # X cần gì
python mathlib_search.py uses Finset.sum_comm              # ai dùng X
python mathlib_search.py tree Finset.sum_comm --depth 2    # cây phụ thuộc
python mathlib_search.py serve --port 8765                 # trang web cục bộ http://127.0.0.1:8765
```
Thêm `--json` để lấy kết quả dạng JSON.

### Tìm theo cấu trúc

Mỗi phát biểu được phân tích thành cây biểu thức. Biến bị trừu tượng hoá (đánh số theo thứ tự xuất hiện).
Ký hiệu được đưa về tên đầu (`√x` → `sqrt`, `x > y` → `y < x`). Phép giao hoán/kết hợp được làm phẳng và sắp xếp, `∀` ở đầu được bỏ.
Tập giả thiết được sắp xếp. Mỗi định lý có:
- `N`: băm dạng chuẩn của (giả thiết + kết luận); `C`: băm của kết luận. Truy vấn được chuẩn hoá cùng cách, nên một lần tra là trúng (O(1)).
- `R1..R3`, `T1..T3`, `S1..S3`: khung gốc, khung của đích cuối (sau `→`), khung mọi cây con, đến độ sâu 3. Đây là khoá kiểu cây phân biệt, giá trị xếp theo độ phổ biến.

Chế độ `auto`: dạng chuẩn → khớp mẫu kết luận → `goal` (định lý tổng quát hơn) → `sub` (mẫu nằm đâu đó).

### Ngôn ngữ tự nhiên → Lean

Không cần LLM. Tên và phát biểu được "nói thành lời" (`Nat.Prime.two_le` → "natural number prime two less than or equal"; `∑` → "sum").
Kết quả gộp từ:
- BM25 (Tantivy) trên tên, docstring, phát biểu đã nói thành lời và bí danh;
- vector ngữ nghĩa;
- tìm cấu trúc, nếu câu hỏi trông giống Lean.

Câu dạng quen thuộc ("exponential of a sum is the product of exponentials") còn được chuyển bằng luật thành mẫu Lean (`Real.exp (a + b) = Real.exp a * Real.exp b`) rồi tra dạng chuẩn.
Vector dùng chỉ mục IVF 512 cụm (quét khoảng 9% vector), nên mỗi lần tìm mất khoảng 1 ms thay vì 30 ms.
Các danh sách được trộn bằng Reciprocal Rank Fusion. Mỗi kết quả kèm "luồng": các bổ đề mà chứng minh của nó dùng (từ đồ thị phụ thuộc chính xác), để thấy bài được ghép từ những mảnh nào.

## API Python (cho các chương trình khác, ví dụ bộ suy luận)

```python
import sys; sys.path.insert(0, 'data')
from mathlib_search import MathlibDB
db = MathlibDB('data', hot=False)      # hot=True: nạp chỉ mục tên vào RAM (tra 0,5 µs)
db.get('add_comm')            # bản ghi: id, name, kind, origin, module, file, line, statement, docstring, n_uses, n_needs
db.show('add_comm')           # + source (mã nguồn, chứng minh), opens, variables, attrs, origin_name
db.name('Finset.sum_', 20)    # tìm theo tên
db.text('prime infinite', 20) # từ khoá BM25
db.stmt('Nat.Prime p *', 20)  # chuỗi ký hiệu
db.struct('a * b = b * a', mode='auto', limit=20)  # cấu trúc; mỗi kết quả có trường 'match'
db.ask('mean value theorem', limit=10)             # ngôn ngữ tự nhiên; mỗi kết quả có 'score' và 'flow'
db.chain('(h : 0 < x) : 0 < Real.exp x * x', depth=2)  # cây: định lý, mục tiêu con, mảnh đóng từng mục tiêu con
db.needs('IsCompact.image'); db.uses('Finset.sum_comm')
db.needs_g[i], db.uses_g[i]   # mảng kề thô (memoryview uint32), i = id
db.needs_g.closure(i, depth=None)  # {id: độ sâu}
db.proof('irrational_sqrt_two')    # mã nguồn chứng minh
```
Biểu diễn cây (`lean_struct.py`): `('v', tên)` là biến, `('c', tên)` là hằng, `('a', đầu, (đối số,...))` là áp dụng.
`lean_struct.parse_statement(sig)` trả về (cây kết luận, [cây giả thiết], biến cục bộ). `normalize`, `nf_hash`, `match`, `subterms` dùng được trực tiếp.

### Suy ngược ghép mảnh (`chain`)

Với một mục tiêu, `chain` tìm định lý có kết luận khớp (kể cả khớp bậc cao `?f x`). Sau đó nó thay biến vào giả thiết để được mục tiêu con. Mỗi mục tiêu con được xử lý theo một trong ba cách:
- đóng bằng định lý không giả thiết, tra bằng băm dạng chuẩn;
- đánh dấu là giả thiết đã có;
- tra tiếp, đến độ sâu cho trước.

Cách này chỉ dùng truy xuất, không cần Lean. Kết quả là gợi ý; muốn chắc chắn thì kiểm lại bằng Lean.

## Cập nhật khi Mathlib thay đổi

```
python tools/update.py --check                    # có bản Mathlib mới không (cần mạng)
python tools/update.py                            # tải commit mới, dựng lại, đổi chỗ an toàn (giữ data.prev)
python tools/update.py --src /duong/dan/mathlib4  # không mạng: dùng mã nguồn đã chép sang
```
Khi dựng lại, vector của các khai báo không đổi được dùng lại; chỉ phần mới hoặc đã đổi được nhúng lại.
Danh sách khai báo thêm/bớt/đổi được ghi vào `data/changes/<commit>.json`. Đồ thị chính xác từ MathlibGraph
giữ nguyên ở commit `534cf0b` cho tới khi có bản MathlibGraph mới; cạnh suy từ mã nguồn luôn theo commit hiện tại.

## Dựng từ đầu (máy có mạng)

```
pip install -r tools/requirements.txt -r tools/requirements-build.txt
python tools/update.py --force
python tools/pack.py data pack     # đóng gói thành phần ≤ 95 MB + manifest SHA-256
```

## Giới hạn cần biết

- Phát biểu lấy từ mã nguồn, chưa qua elaborator. Đối số ngầm, coercion và kiểu do `variable` đưa vào không hiện trong phát biểu, nhưng có trong trường `variables`.
- Phát biểu của bản `to_additive`/`to_dual` được dịch tự động bằng ký hiệu (đánh dấu ≈). Thứ tự đối số của `•` có thể sai.
- Phụ thuộc suy từ mã nguồn bỏ sót ký pháp dấu chấm trên biến cục bộ (`hs.image`). Cạnh chính xác từ MathlibGraph bù phần này cho các khai báo có từ trước tháng 2/2026.
