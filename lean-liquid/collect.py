"""Collect Lean 4 proofs from the downloaded sources into data/raw.jsonl.
Test problems (ProofOptimizer demo miniF2F/Putnam) are kept separately in data/test_po.jsonl,
and any training proof whose theorem name matches a test name is dropped."""
import json, glob, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import split_file, clean_proof, ntok
E = os.environ.get('EXT_DIR', '/home/user/ext')

def load_js(path):
    s = open(path).read()
    return json.loads(s[s.find('['):].rstrip().rstrip(';'))

test = []
for split, f in [('minif2f', 'data_minif2f.js'), ('putnam', 'data_putnam.js'), ('imo', 'data_imo.js')]:
    for i, r in enumerate(load_js(f'{E}/po_site/data/{f}')):
        a, b = split_file(r['orig_proof']), split_file(r['simp_proof'])
        if not a or not b:
            continue
        test.append(dict(id=f'po_{split}_{i}', split=split, name=a['name'], header=a['header'],
                         statement=a['statement'], proof=a['proof'], po_proof=b['proof'],
                         po_statement=b['statement'],
                         po_orig_len=int(r['orig_proof_length']), po_simp_len=int(r['simp_proof_length'])))
test_names = {t['name'] for t in test}
# miniF2F names (both valid and test) from Goedel's minif2f.jsonl, to keep test-adjacent problems out
mf_names = set()
for l in open(f'{E}/Goedel-LM_Goedel-Prover-V2/dataset/minif2f.jsonl'):
    d = json.loads(l)
    if d.get('split', 'test') == 'test':
        mf_names.add(d['name'])

rows = []
def add(src, path, text):
    s = split_file(text)
    if not s:
        return
    if s['name'] in test_names or s['name'] in mf_names:
        return
    if 'sorry' in s['proof'] or 'admit' in s['proof']:
        return
    rows.append(dict(id=f'{src}:{os.path.basename(path)}', source=src, **s))

for p in sorted(glob.glob(f'{E}/gwb/GoedelProofs/*.lean')):
    add('workbook', p, open(p).read())
for p in sorted(glob.glob(f'{E}/z_ds/**/*.lean', recursive=True)):
    add('dsv2_minif2f', p, open(p).read())
for p in sorted(glob.glob(f'{E}/z_seed/**/*.lean', recursive=True)):
    add('seed_imo', p, open(p).read())
# extra test-side inputs (other provers' proofs of the miniF2F test problems)
extra = []
for p in sorted(glob.glob(f'{E}/z_kim/**/src/*.lean', recursive=True)):
    s = split_file(open(p).read())
    if s: extra.append(dict(id=f'kimina:{os.path.basename(p)}', source='kimina', **s))
for p in sorted(glob.glob(f'{E}/z_ds/test/*.lean')):
    s = split_file(open(p).read())
    if s: extra.append(dict(id=f'dsv2test:{os.path.basename(p)}', source='dsv2_test', **s))

os.makedirs('data', exist_ok=True)
with open('data/raw.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open('data/test_po.jsonl', 'w') as f:
    for r in test: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open('data/test_extra.jsonl', 'w') as f:
    for r in extra: f.write(json.dumps(r, ensure_ascii=False) + '\n')
from collections import Counter
print('train sources', Counter(r['source'] for r in rows))
print('test', Counter(t['split'] for t in test), 'extra', Counter(r['source'] for r in extra))
import statistics as st
L = [ntok(clean_proof(r['proof'])) for r in rows]
print('train proof tokens median', st.median(L), 'mean', sum(L)/len(L), 'max', max(L))
