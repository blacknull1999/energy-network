"""Dựng lại các tệp dữ liệu không đưa lên repo (nguồn bên thứ ba chưa rõ giấy phép phân phối lại).

Chạy sau `bash setup.sh` và `python3 collect.py` (tạo data/raw.jsonl, data/test_po.jsonl, data/test_extra.jsonl):

    python3 make_splits.py

Tạo:
- data/test_minif2f.jsonl, data/test_putnam_imo.jsonl: tách từ data/test_po.jsonl theo trường split
- data/shorten_in.jsonl: đúng 3.536 chứng minh đã dùng, theo danh sách data/ids/shorten_in_ids.txt
- data/raw.jsonl.gz, data/shorten_in.jsonl.gz: bản nén
data/pairs_real.jsonl (cặp dài -> ngắn đã được Lean kiểm tra) dựng bằng shorten.py, xem README.
"""
import gzip, json, shutil

po = [json.loads(l) for l in open('data/test_po.jsonl', encoding='utf-8')]
for fn, splits in (('test_minif2f', {'minif2f'}), ('test_putnam_imo', {'putnam', 'imo'})):
    with open(f'data/{fn}.jsonl', 'w', encoding='utf-8') as f:
        for d in po:
            if d['split'] in splits:
                d = dict(d, source='po_' + d['split'])
                f.write(json.dumps(d, ensure_ascii=False) + '\n')

raw = {}
for l in open('data/raw.jsonl', encoding='utf-8'):
    d = json.loads(l)
    raw.setdefault(d['id'], d)
ids = [x for x in open('data/ids/shorten_in_ids.txt', encoding='utf-8').read().split('\n') if x]
missing = [i for i in ids if i not in raw]
with open('data/shorten_in.jsonl', 'w', encoding='utf-8') as f:
    for i in ids:
        if i in raw:
            f.write(json.dumps(raw[i], ensure_ascii=False) + '\n')
print(f'shorten_in: {len(ids) - len(missing)}/{len(ids)} chứng minh' + (f', thiếu {len(missing)}' if missing else ''))

for fn in ('raw.jsonl', 'shorten_in.jsonl'):
    with open(f'data/{fn}', 'rb') as fi, gzip.open(f'data/{fn}.gz', 'wb') as fo:
        shutil.copyfileobj(fi, fo)
print('Xong.')
