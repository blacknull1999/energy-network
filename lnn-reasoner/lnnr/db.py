"""Adapter to the project's fast Mathlib store (mathlib-db: LMDB + Tantivy + mmap CSR).
Used for: building the premise pool from the current Mathlib, exact-match lookup of a statement,
keyword (BM25) hits, and the dependency flow of each suggested premise."""
import os, sys, json


class FastDB:
    def __init__(self, folder):
        folder = os.path.abspath(folder)
        sys.path.insert(0, folder)
        from mathlib_search import MathlibDB
        self.db = MathlibDB(folder, hot=False)

    def records(self, kinds=('theorem', 'lemma')):
        with self.db.kv_env.begin() as tx:
            for _, v in tx.cursor(db=self.db.kv_rec):
                r = json.loads(v)
                if r['kind'] in kinds and r.get('statement'):
                    yield r

    def exact(self, stmt, limit=3):
        """theorems whose normalised statement matches exactly (structure hash), if any."""
        try:
            hits = self.db.struct(stmt, mode='auto', limit=limit)
        except Exception:
            return []
        return [h['name'] for h in hits if h.get('match') == 'exact']

    def keyword(self, q, limit=20):
        try:
            return [r['name'] for r in self.db.text(q, limit)]
        except Exception:
            return []

    def needs(self, name, kinds=('theorem', 'lemma'), limit=8):
        try:
            return [r['name'] for r in self.db.needs(name) if r['kind'] in kinds][:limit]
        except Exception:
            return []

    def meta(self):
        return self.db.meta()
