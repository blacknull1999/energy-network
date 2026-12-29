# Cách đẩy mã và dữ liệu lên GitHub

> Đã đẩy lên repo energy-network: các tệp lớn nằm trong Git LFS (không dùng Release). Xem README.md ở gốc repo.

Bố cục thư mục (sẵn sàng làm một repo):

```
mathlib-db/
  README.md            hướng dẫn tiếng Việt
  SHIPPING.md          tệp này
  .gitignore           bỏ data/, data.prev/, data.new/, src/, __pycache__/
  tools/               toàn bộ mã: dựng, cập nhật, tra cứu, đo, đóng gói (nhỏ, đưa thẳng vào git)
  pack/                dữ liệu đã dựng: 11 phần .tar.gz ≤ 95 MiB + manifest.json (SHA-256)
  hf/MathlibGraph/     bản sao dữ liệu MathlibGraph (Apache-2.0), 424 MB, chỉ cần khi dựng lại
```

## Tệp lớn và cách gửi

| Tệp | Cỡ | Nên gửi bằng |
|---|---|---|
| `tools/*` | < 1 MB | git thường |
| `pack/*.part000..010` | 11 phần ≤ 99,6 MB, tổng 998 MB | **GitHub Release asset** (giới hạn 2 GB/tệp, không làm nặng lịch sử git). Nếu muốn nằm trong repo: Git LFS. Mỗi phần nằm dưới giới hạn cứng 100 MB/tệp, nên có thể đẩy bằng git thường, nhưng GitHub sẽ cảnh báo và repo sẽ nặng |
| `pack/manifest.json` | 11 KB | git thường (để kiểm tra SHA-256) |
| `hf/MathlibGraph/*` | 424 MB, tệp lớn nhất 86 MB | không cần đẩy: tải lại từ Hugging Face `MathNetwork/MathlibGraph` khi dựng. Nếu cần bản offline: Release asset |
| `data/` (sau khi giải nén) | 1,6 GB | không đẩy: là dữ liệu dẫn xuất, dựng lại bằng `tools/update.py --force` hoặc giải nén từ `pack/` |

Gợi ý: commit `tools/`, `README.md`, `SHIPPING.md`, `.gitignore`, `pack/manifest.json`; tạo Release `data-e15f7cd33649` và đính 11 phần `pack/*.part*` làm asset.
Trên máy không có mạng: tải 11 phần cùng manifest về `pack/`, rồi chạy `python tools/unpack.py pack`.
