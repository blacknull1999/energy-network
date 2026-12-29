"""Lean-aware tokenizer: identifiers -> full name + dotted parts + snake_case pieces."""
import re, collections, json
import numpy as np

TOK = re.compile(r"[()\[\]{}⟨⟩,]|[^\s()\[\]{}⟨⟩,]+")
IDENT = re.compile(r"^[A-Za-z_\u0370-\u03ff\u1d00-\u1dbf\u2100-\u214f𝓐-𝔷][\w.'!?\u2080-\u209c\u1d62-\u1d6a]*$")
PAD, UNK, NAME, STMT = 0, 1, 2, 3
SPECIAL = ['<pad>', '<unk>', '<name>', '<stmt>']


def pieces(text, max_len=None):
    out = []
    for t in TOK.findall(text or ''):
        if IDENT.match(t) and len(t) > 1:
            out.append(t)
            parts = [p for p in t.split('.') if p]
            if len(parts) > 1:
                out.extend(parts)
            for p in parts:
                sub = [s for s in p.split('_') if s]
                if len(sub) > 1:
                    out.extend('_' + s for s in sub)
        else:
            out.append(t)
        if max_len and len(out) >= max_len:
            break
    return out


def premise_text(name, stmt):
    return ['<name>'] + pieces(name) + ['<stmt>'] + pieces(stmt)


def query_text(stmt, name=None):
    return (['<name>'] + pieces(name) if name else []) + ['<stmt>'] + pieces(stmt)


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @classmethod
    def build(cls, seqs, min_freq=3, max_size=80000):
        c = collections.Counter()
        for s in seqs:
            c.update(s)
        words = [w for w, n in c.most_common(max_size) if n >= min_freq and w not in SPECIAL]
        return cls(SPECIAL + words)

    def encode(self, seq, max_len):
        ids = [self.stoi.get(t, UNK) for t in seq[:max_len]]
        return ids + [PAD] * (max_len - len(ids))

    def encode_many(self, seqs, max_len):
        return np.array([self.encode(s, max_len) for s in seqs], dtype=np.int32)

    def save(self, path):
        json.dump(self.itos, open(path, 'w'), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))
