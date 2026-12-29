#!/usr/bin/env python3
"""Tải lại dataset MathlibGraph (Hugging Face `MathNetwork/MathlibGraph`, Apache-2.0) vào hf/MathlibGraph/.

Chỉ cần khi dựng lại kho từ đầu (tools/update.py --force) hoặc chạy lnn-reasoner/prep_data.py.
Bản dựng sẵn trong pack/ (GitHub Release) đã chứa sẵn các cạnh phụ thuộc lấy từ dataset này.

    pip install huggingface_hub
    python3 hf/fetch_mathlibgraph.py

Revision cố định là bản đã dùng khi dựng kho (xem hf/README.md). Hai tệp lớn được nén lại thành
.csv.gz giống bản đã dùng, để tools/build_db.py đọc đúng tên tệp.
"""
import gzip, os, shutil

REVISION = '8c706461fe266802197b62af324de12a3f1aa7fb'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'MathlibGraph')


def main():
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id='MathNetwork/MathlibGraph', repo_type='dataset',
                      revision=REVISION, local_dir=OUT)
    for name in ('edges.csv', 'mathlib_edges.csv'):
        src = os.path.join(OUT, name)
        if os.path.exists(src):
            with open(src, 'rb') as fi, gzip.open(src + '.gz', 'wb', compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
            os.remove(src)
    print('Xong:', OUT)


if __name__ == '__main__':
    main()
