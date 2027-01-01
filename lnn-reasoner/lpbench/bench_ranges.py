"""Locate the source line range of every LeanHammer test/valid theorem in Mathlib 58f6e1a, so their proof states are kept out of training."""
import json, re, pickle, os
SRC = '/home/user/mi/src'
names = []
for fn in ['test.json', 'val.json']:
    for d in json.load(open(f'/home/user/lp/raw/{fn}')):
        names.append(d['full_name'])
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
mod_of = {r['name']: r['module'] for s in b for r in b[s]}
start_re = re.compile(r"^(?:@\[[^\]]*\]\s*)*(?:private |protected |noncomputable |nonrec )*(theorem|lemma|def|instance|abbrev|structure|class|inductive|example|irreducible_def|alias)\b(\s+(\S+))?")
top_re = re.compile(r"^(?:@\[|theorem|lemma|def|instance|abbrev|structure|class|inductive|example|end |namespace |section|variable|open |noncomputable|private|protected|attribute|alias|irreducible_def|/--|#|set_option|lemma|universe|omit|include|nonrec)")
files = {}
ranges = {}; whole = set(); miss = []
for n in names:
    m = mod_of.get(n)
    if m is None:
        # find module from LP decls not available -> try path by trying all? mark miss
        miss.append(n); continue
    p = f"{SRC}/{m.replace('.', '/')}.lean"
    if not os.path.exists(p):
        whole.add(m); miss.append(n); continue
    if p not in files:
        files[p] = open(p, encoding='utf-8').read().split('\n')
    L = files[p]; found = None
    parts = n.split('.')
    sufs = {'.'.join(parts[i:]) for i in range(len(parts))}
    for i, ln in enumerate(L):
        mm = start_re.match(ln)
        if mm and mm.group(1) in ('theorem', 'lemma') and mm.group(3) and mm.group(3).strip('«»') in sufs:
            found = i; break
    if found is None:
        whole.add(m); miss.append(n); continue
    j = found + 1
    while j < len(L) and not (L[j] and not L[j][0].isspace() and top_re.match(L[j])):
        j += 1
    ranges.setdefault(m, []).append((found + 1, j))  # 1-based start line, exclusive end
pickle.dump({'ranges': ranges, 'whole_modules': whole}, open('/home/user/lp/v2/bench_ranges.pkl', 'wb'))
print('names', len(names), 'located', sum(len(v) for v in ranges.values()), 'missing', len(miss), 'whole modules excluded', len(whole), miss[:10])
