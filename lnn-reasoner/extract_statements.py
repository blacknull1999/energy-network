"""Extract declaration statements (signature text + docstring) from a Mathlib4 checkout.
Usage: python3 -I extract_statements.py <mathlib_root> <out.parquet>
"""
import re, sys, os
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
KW = r'(theorem|lemma|def|abbrev|instance|structure|class|inductive|proof_wanted)'
DECL = re.compile(r'^((?:@\[[^\]]*\]\s*)*)((?:(?:private|protected|noncomputable|nonrec|partial|unsafe|scoped|local)\s+)*)' + KW + r'\b\s*(.*)$')
NS = re.compile(r'^namespace\s+(\S+)')
SEC = re.compile(r'^(section|noncomputable section)\b\s*(\S*)')
END = re.compile(r'^end\b\s*(\S*)')
COMMENT_BLOCK = re.compile(r'/-(?!-).*?-/', re.S)

def strip_line_comment(s):
    i = s.find('--')
    return s if i < 0 else s[:i]

rows = []
for dp, _, fs in os.walk(os.path.join(root, 'Mathlib')):
    for f in fs:
        if not f.endswith('.lean'):
            continue
        path = os.path.join(dp, f)
        module = os.path.relpath(path, root)[:-5].replace(os.sep, '.')
        src = open(path, encoding='utf-8').read()
        src = COMMENT_BLOCK.sub(lambda m: '\n' * m.group(0).count('\n'), src)  # keep docstrings /-- -/
        lines = src.split('\n')
        stack = []  # (kind, name)
        doc = None
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if s.startswith('/--'):
                buf = [s]
                while '-/' not in buf[-1] and i + 1 < len(lines):
                    i += 1; buf.append(lines[i].strip())
                doc = ' '.join(buf)[3:].rsplit('-/', 1)[0].strip()
                rest = ' '.join(buf).rsplit('-/', 1)[1].strip()
                if not rest:
                    i += 1; continue
                s = rest; ln = rest
            if ln and not ln[0].isspace():
                m = NS.match(s)
                if m:
                    stack.append(('ns', m.group(1))); doc = None; i += 1; continue
                m = SEC.match(s)
                if m:
                    stack.append(('sec', m.group(2))); i += 1; continue
                m = END.match(s)
                if m and stack:
                    nm = m.group(1)
                    # pop to matching
                    for j in range(len(stack) - 1, -1, -1):
                        if stack[j][1] == nm or (nm == '' and stack[j][1] == ''):
                            del stack[j:]; break
                    else:
                        stack.pop()
                    i += 1; continue
                m = DECL.match(s)
                if m:
                    attrs, mods, kw, rest = m.groups()
                    buf = [strip_line_comment(rest)]
                    j = i
                    # gather continuation until ':=' / ' where' / line starting with '|' at top level or next column-0 line
                    while True:
                        joined = ' '.join(buf)
                        if ':=' in joined or re.search(r'\swhere(\s|$)', joined) or j + 1 >= len(lines):
                            break
                        nxt = lines[j + 1]
                        if nxt.strip().startswith('|') or (nxt and not nxt[0].isspace()):
                            break
                        j += 1; buf.append(strip_line_comment(nxt).strip())
                    joined = ' '.join(buf)
                    sig = re.split(r':=|\swhere(?:\s|$)', joined, 1)[0].strip()
                    name = ''
                    if kw != 'instance' or (sig and not sig.startswith(('(', '[', '{', ':'))):
                        parts = sig.split(None, 1)
                        if parts:
                            name = parts[0]
                            sig = parts[1] if len(parts) > 1 else ''
                    if name:
                        if name.startswith('_root_.'):
                            full = name[7:]
                        else:
                            ns = '.'.join(n for k, n in stack if k == 'ns')
                            full = (ns + '.' + name) if ns else name
                        rows.append(dict(name=full, kind=kw, module=module, statement=re.sub(r'\s+', ' ', sig)[:2000],
                                         doc=doc, attrs=attrs.strip(), line=i + 1))
                    doc = None
                    i = j + 1; continue
                if s and not s.startswith('--'):
                    doc = doc if s.startswith('@[') else None
            i += 1

df = pd.DataFrame(rows)
df.to_parquet(out)
print(len(df), df.kind.value_counts().to_dict())
