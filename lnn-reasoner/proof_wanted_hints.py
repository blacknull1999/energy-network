"""For every `proof_wanted` in Mathlib, collect the names that Mathlib's own comments around it
mention as the intended proof route (e.g. "use IsImmersion.comp and IsEmbedding.comp").
These human hints are a check for the model's suggested direction on statements with no proof.
Usage: python3 -I proof_wanted_hints.py <mathlib_root> <statements.parquet> <out.json>
"""
import sys, os, re, json
import pandas as pd
root, stp, out = sys.argv[1:4]
st = pd.read_parquet(stp)
pw = st[st.kind == 'proof_wanted']
thm_names = st[st.kind.isin(['theorem', 'lemma', 'def'])].name
names = set(thm_names)
short = {}
for n in thm_names:
    short.setdefault(n.split('.')[-1], []).append(n)
res = []
for _, r in pw.iterrows():
    path = os.path.join(root, r.module.replace('.', '/') + '.lean')
    lines = open(path, encoding='utf-8').read().split('\n')
    lo = max(0, r.line - 12); ctx = lines[lo:r.line - 1]
    # stop at the previous declaration so its comments are not counted (skip lines inside /- -/ blocks)
    inside, last_code = False, -1
    for j, t in enumerate(ctx):
        st_ = t.strip()
        if inside:
            if '-/' in st_:
                inside = False
            continue
        if st_.startswith('/-'):
            inside = '-/' not in st_[2:]
            continue
        if st_ and not st_.startswith('--') and not st_.startswith('@['):
            last_code = j
    ctx = ctx[last_code + 1:]
    # keep only comment text just above the declaration
    com = ' '.join(ctx)
    mentioned = re.findall(r'`([^`\s]+)`', com) + re.findall(r'\b(?:use|using|combine|together|and|with)\s+`?([A-Za-z][\w.]+)', com)
    hint = []
    for m in mentioned:
        m = m.strip('`.,')
        if len(m) < 4 or not ('_' in m or '.' in m):
            continue
        if m in names:
            hint.append(m)
        elif m.split('.')[-1] in short:
            cands = [x for x in short[m.split('.')[-1]] if x == m or x.endswith('.' + m)]
            if 0 < len(cands) <= 3:
                hint.extend(cands)
    res.append(dict(name=r['name'], module=r.module, comment=com.strip()[:400], hint_names=sorted(set(hint))))
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
for x in res:
    if x['hint_names']:
        print(x['name'], '->', x['hint_names'])
