# MathlibGraph (Hugging Face) — bản tải về

- Nguồn: dataset `MathNetwork/MathlibGraph` trên Hugging Face, giấy phép Apache-2.0
- Revision (commit) đã tải: `8c706461fe266802197b62af324de12a3f1aa7fb` (lastModified 2026-04-06)
- Snapshot Mathlib theo `v2/summary.json`: commit `534cf0b`, ngày 2026-02-02, Lean `v4.28.0-rc1`
- Tải ngày 2026-12-29. Đủ 22/22 file của dataset.
- Kiểm tra: kích thước khớp danh sách file của dataset; 9 file LFS khớp sha256 của Hugging Face; số dòng khớp README/summary của dataset.

## Lưu ý: hai file nén gzip

Thư mục dự án giới hạn mỗi file dưới khoảng 500 MiB, nên hai file lớn nhất được lưu dạng `.csv.gz`
(giải nén ra đúng byte gốc, sha256 đã kiểm tra lại sau khi giải nén):

| File lưu | Gốc | Kích thước gốc | sha256 của file gốc |
|---|---|---|---|
| `edges.csv.gz` (75.1 MB) | `edges.csv` | 753,711,915 | 78b20d6311388159bdab03ddfb68d5ef5687ced629ee04a99d9880bcd043a08f |
| `mathlib_edges.csv.gz` (58.1 MB) | `mathlib_edges.csv` | 584,463,744 | 5e1426b2304a97924cca1e48fa22d76620e1cb7bbb496a1bd9dd742cc6906922 |

pandas, DuckDB, Polars đọc thẳng `.csv.gz`; hoặc `gzip -dc edges.csv.gz > edges.csv`.

## Danh sách file (đường dẫn trong `MathlibGraph/`)

| File | Byte (gốc) | Dòng dữ liệu (không tính header) | Cột |
|---|---|---|---|
| `edges.csv.gz` | 753,711,915 | 10,889,011 | source,target,is_explicit,is_simplifier — toàn môi trường (Lean+Std+Mathlib) |
| `nodes.csv` | 51,121,872 | 633,364 | name,kind,module — toàn môi trường |
| `mathlib_edges.csv.gz` | 584,463,744 | 8,436,366 | source,target,is_explicit,is_simplifier — cạnh khai báo Mathlib |
| `mathlib_nodes.csv` | 17,813,672 | 317,655 | name,kind,module — trước khử trùng lặp |
| `v2/declaration/nodes.csv` | 37,905,777 | 308,129 | 11 cột (degree, pagerank, betweenness, community_id, dag_layer…) |
| `v2/declaration/metrics.csv` | 57,521,366 | 308,129 | 20 cột (thêm file_module, is_tactic_proof, tactic…; README dataset ghi 11 cột nhưng file có 20) |
| `v2/module/nodes.csv` | 323,577 | 7,564 | module,decl_count |
| `v2/module/edges.csv` | 1,680,350 | 20,881 | source,target,is_exported |
| `v2/module/metrics.csv` | 987,528 | 7,564 | 10 cột |
| `v2/namespace/nodes.csv` | 308,113 | 10,097 | namespace,decl_count,in_cycle,scc_id |
| `v2/namespace/edges.csv` | 10,799,848 | 332,081 | source,target,weight |
| `v2/namespace/metrics.csv` | 844,078 | 10,097 | 11 cột |
| `mechanisms.ndjson` | 86,007,387 | 700,365 dòng JSON | |
| `tactic_usage.ndjson` | 45,050,618 | 235,586 dòng JSON | |
| `v2/summary.json` | 2,228 | — | thống kê tổng hợp |
| `summary.md` | 1,035 | — | thống kê bản v1 |
| `README.md` | 10,028 | — | thẻ dataset gốc |
| `experiments/*.json` (4 file) | 903–2,721 | — | kết quả thí nghiệm của tác giả |
| `.gitattributes` | 3,090 | — | |

Ghi chú từ `summary.md` của dataset: một số cạnh trong `edges.csv` trỏ tới node không có trong `nodes.csv` (15,914 nguồn, 12,885 đích thiếu).
