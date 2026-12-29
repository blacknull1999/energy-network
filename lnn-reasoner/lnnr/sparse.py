"""Keyword (TF-IDF over Lean tokens) retrieval, chunked so it fits in memory.
This stands in for the project's keyword layer (Tantivy/BM25 in the mathlib-db folder) when it is not available."""
import numpy as np, scipy.sparse as sp, pickle, os
from sklearn.feature_extraction.text import TfidfVectorizer
from .tok import premise_text, query_text


def _ident(x):
    return x


class Keyword:
    def __init__(self, pool=None, path=None):
        if path and os.path.exists(f'{path}/tfidf.pkl'):
            self.vec = pickle.load(open(f'{path}/tfidf.pkl', 'rb'))
            self.PX = sp.load_npz(f'{path}/tfidf_pool.npz')
        else:
            self.vec = TfidfVectorizer(analyzer=_ident, sublinear_tf=True, min_df=2, dtype=np.float32)
            self.PX = self.vec.fit_transform([premise_text(n, s) for n, s in zip(pool.name, pool.statement)]).tocsr()
            if path:
                os.makedirs(path, exist_ok=True)
                pickle.dump(self.vec, open(f'{path}/tfidf.pkl', 'wb')); sp.save_npz(f'{path}/tfidf_pool.npz', self.PX)
        self.PXT = self.PX.T.tocsr()

    def topk(self, stmts, k=100, exclude=None, chunk=128):
        QX = self.vec.transform([query_text(s) for s in stmts])
        I = np.zeros((len(stmts), k), np.int64); S = np.zeros((len(stmts), k), np.float32)
        for i in range(0, len(stmts), chunk):
            M = (QX[i:i + chunk] @ self.PXT).toarray()
            if exclude is not None and len(exclude):
                M[:, exclude] = -1
            j = np.argpartition(-M, k, 1)[:, :k]
            sv = np.take_along_axis(M, j, 1)
            o = np.argsort(-sv, 1)
            I[i:i + chunk] = np.take_along_axis(j, o, 1); S[i:i + chunk] = np.take_along_axis(sv, o, 1)
        return I, S


def keyword_scores(kw, stmts, cand):
    """TF-IDF score of each candidate (rows of cand) for each statement."""
    QX = kw.vec.transform([query_text(s) for s in stmts]).tocsr()
    out = np.zeros(cand.shape, np.float32)
    for i in range(len(stmts)):
        out[i] = (kw.PX[cand[i]] @ QX[i].T).toarray().ravel()
    return out


def merge_lists(a, b, K):
    """Alternate two ranked lists, keep first K unique ids."""
    out, seen = [], set()
    for x, y in zip(a, b):
        for v in (x, y):
            if v not in seen:
                seen.add(v); out.append(v)
                if len(out) == K:
                    return out
    return out


def rrf(lists, k=60, top=100):
    sc = {}
    for L in lists:
        for r, v in enumerate(L):
            sc[v] = sc.get(v, 0) + 1 / (k + r + 1)
    return [v for v, _ in sorted(sc.items(), key=lambda t: -t[1])[:top]]
