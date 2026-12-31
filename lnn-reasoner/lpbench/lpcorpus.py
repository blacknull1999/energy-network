"""Rebuild the LeanPremise (LeanHammer) premise corpus in the exact order used for their precomputed embeddings."""
import os, json, glob
MODULE_BLACKLIST = ["Aesop", "Auto", "Cli", "CodeAction", "DocGen4", "Duper", "ImportGraph", "Lake", "Lean", "LeanSearchClient", "Linter", "Mathport",
                    "MD4Lean", "Plausible", "ProofWidgets", "Qq", "QuerySMT", "Tactic", "TacticExtra", "Test", "Testing", "UnicodeBasic", "Util"]
NAME_BLACKLIST = ["Lean", "Lake", "Qq"]


def premise_string(d):
    s = f"{d['kind']} {d['name']} {' '.join(d['args'])} : {d['type']}"
    if d.get('doc') is not None:
        s = f"/-- {d['doc'].strip()} -/\n{s}"
    return s


def load_corpus(base):
    black = set(json.load(open(f'{base}/HammerBlacklist.jsonl'))['hammerBlacklist'])
    allp, prem, seen = [], [], set()
    for fn in sorted(os.listdir(f'{base}/Declarations')):
        if not fn.endswith('.jsonl'):
            continue
        mod = fn[:-6]
        for ln in open(f'{base}/Declarations/{fn}'):
            try:
                d = json.loads(ln)
            except Exception:
                continue
            d['module'] = mod
            allp.append(d)
            if d['name'] in black or any(b in mod.split('.') for b in MODULE_BLACKLIST) or \
               any(b in d['name'].split('.') for b in NAME_BLACKLIST) or d['type'].startswith('Lean.'):
                continue
            if d['name'] in seen:
                continue
            seen.add(d['name']); prem.append(d)
    imports = {}
    for fn in os.listdir(f'{base}/Imports'):
        if fn.endswith('.jsonl'):
            imports[fn[:-6]] = {json.loads(l)['name'] for l in open(f'{base}/Imports/{fn}')}
    return prem, allp, imports
