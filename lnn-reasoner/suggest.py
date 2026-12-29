"""Suggest a proof direction for a Lean statement (solved or not): ranked premises chosen by
energy minimisation over a liquid (CfC) chain model, a proof-flow order, and a tactic sketch.

Usage:
  python3 -I suggest.py --stmt "<binders> : <type>" [--name Foo.bar] [--k 8]
  python3 -I suggest.py --proof-wanted        # run on every `proof_wanted` statement in Mathlib
Paths default to this repo's data/ and runs/ folders.
"""
import sys, os, json, argparse, re
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lnnr.data import load
from lnnr.retrieval import Retriever
from lnnr.model import ChainEnergy, TacticDecoder
from lnnr.langevin import langevin_select, langevin_chains
from lnnr.tok import pieces

K = 32
SLOT_TACTICS = {'rw': 'rw [{}]', 'simp': 'simp [{}]', 'simp_rw': 'simp_rw [{}]', 'rwa': 'rwa [{}]', 'simpa': 'simpa using {}',
                'exact': 'exact {}', 'apply': 'apply {}', 'refine': 'refine {} ?_', 'convert': 'convert {} using 1'}


class Reasoner:
    """pool_dir: folder with pool.parquet (data/ = Mathlib at 534cf0b, data_current/ = Mathlib from mathlib-db).
    db_dir: mathlib-db/data folder; when given, exact-match lookup, BM25 hits and dependency flow come from it."""

    def __init__(self, pool_dir=f'{HERE}/data', run=f'{HERE}/runs/main', energy=f'{HERE}/runs/energy',
                 tac=f'{HERE}/runs/tactics', db_dir=None):
        import pandas as pd
        from lnnr.sparse import Keyword
        self.pool = pd.read_parquet(f'{pool_dir}/pool.parquet')
        self.R = Retriever(run, self.pool)
        if os.path.exists(f'{pool_dir}/pool_emb.pt'):
            self.R.PE = torch.load(f'{pool_dir}/pool_emb.pt').float()
        self.KW = Keyword(path=f'{pool_dir}/keyword' if os.path.exists(f'{pool_dir}/keyword') else f'{run}/keyword')
        self.E = ChainEnergy(); self.E.load_state_dict(torch.load(f'{energy}/energy_cfc.pt')); self.E.eval()
        ck = torch.load(f'{tac}/tactic_decoder.pt', weights_only=False)
        self.tacs = ck['tactics']; self.T = TacticDecoder(len(self.tacs)); self.T.load_state_dict(ck['model']); self.T.eval()
        self.deps = {}
        if os.path.exists(f'{pool_dir}/pp_edges.npy'):
            pp = np.load(f'{pool_dir}/pp_edges.npy')
            for s_, t_ in pp.T:
                self.deps.setdefault(int(s_), []).append(int(t_))
        self.pid = dict(zip(self.pool.name, self.pool.pid))
        self.db = None
        if db_dir:
            from lnnr.db import FastDB
            self.db = FastDB(db_dir)
        self.layer = torch.tensor(self.pool.dag_layer.clip(lower=0).values, dtype=torch.float32)

    def uses(self, p):
        if self.db is not None:
            return self.db.needs(self.pool.name.values[p], limit=5)
        return [self.pool.name.values[q] for q in self.deps.get(p, [])][:5]

    def candidates(self, stmt, qe, excl):
        """hybrid candidate list exactly as in training: dense and keyword lists interleaved, first K unique."""
        from lnnr.sparse import merge_lists, keyword_scores
        ci, _ = self.R.topk(qe, 100, exclude=excl)
        ki, _ = self.KW.topk([stmt], 100, exclude=excl)
        merged = np.array([merge_lists(ci[0].numpy(), ki[0], K)])
        mi = torch.as_tensor(merged)
        sd = (qe.unsqueeze(1) * self.R.PE[mi]).sum(-1)
        sk = torch.as_tensor(keyword_scores(self.KW, [stmt], merged))
        return mi, sd, sk, ci[0].tolist(), ki[0].tolist()

    def suggest(self, stmt, name=None, k=8, exclude_name=True):
        qe = self.R.encode_queries([stmt])
        excl = np.array([self.pid[name]] if (name and exclude_name and name in self.pid) else [], dtype=np.int64)
        ci, sd, sk, dense_list, kw_list = self.candidates(stmt, qe, excl)
        lay = self.layer[ci]; order = lay.argsort(dim=1, stable=True)
        ci = ci.gather(1, order); sd = sd.gather(1, order); sk = sk.gather(1, order); lay = lay.gather(1, order)
        dt = torch.cat([torch.ones(1, 1), (lay[:, 1:] - lay[:, :-1]).clamp(min=0) / 10 + 0.1], 1)
        zs = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
        s = torch.stack([zs(sd), zs(sk)], -1)
        c = self.R.PE[ci]
        with torch.no_grad():
            Eone, r1, _, _ = self.E(qe, c, s, dt, torch.sigmoid(s.mean(-1)))
        zs1 = (r1 - r1.mean()) / (r1.std() + 1e-6)
        # main ranking: one energy-model pass (best on validation); Langevin chains give alternative directions
        mC, EC, rC = langevin_chains(self.E, qe, c, s, dt, init=zs1)
        m = torch.sigmoid(zs1)
        r = r1; Ebest = EC.min().unsqueeze(0)
        rank = r1[0].argsort(descending=True)[:k]
        chosen = [int(ci[0, j]) for j in rank]
        probs = {int(ci[0, j]): float(m[0, j]) for j in rank}
        alts, seen = [], set()
        for e, mm in sorted(zip(EC.tolist(), mC), key=lambda t: t[0]):
            sel = tuple(self.pool.name.values[int(ci[0, j])] for j in mm.argsort(descending=True)[:4] if mm[j] > 0.5)
            if sel and sel not in seen:
                seen.add(sel); alts.append({'energy': round(e, 3), 'premises': list(sel)})
        # proof-flow order: foundations (low dag layer) first; links where a chosen premise uses another
        flow = sorted(chosen, key=lambda p: int(self.layer[p]))
        names_chosen = {self.pool.name.values[p] for p in chosen}
        links = [(self.pool.name.values[a], b) for a in chosen for b in self.uses(a) if b in names_chosen]
        p_sum = (m[0].unsqueeze(-1) * c[0]).sum(0, keepdim=True) / (m[0].sum() + 1e-6)
        gen = self.T.generate(qe, p_sum, 10)[0].tolist()
        tac = []
        for t in gen:
            if t >= len(self.tacs):
                break
            tac.append(self.tacs[t])
        # fill premise slots in flow order (most specific premises go to closing tactics)
        names = [self.pool.name.values[p] for p in sorted(chosen, key=lambda p: -probs[p])]
        lines, used = [], 0
        for t in tac[:6]:
            if t in SLOT_TACTICS and used < len(names):
                take = 2 if t in ('rw', 'simp', 'simp_rw', 'rwa') else 1
                lines.append(SLOT_TACTICS[t].format(', '.join(names[used:used + take]))); used += take
            else:
                lines.append(t + ('  -- ?' if t in ('have', 'obtain', 'intro', 'rcases', 'rintro', 'use', 'induction', 'cases', 'by_cases', 'ext') else ''))
        exact = []
        if self.db is not None:
            from lnnr.tok import IDENT
            ops = lambda t: {x for x in pieces(t) if not IDENT.match(x) and x not in '()[]{}⟨⟩,:' and 'Type' not in x and 'Sort' not in x and x not in ('ℕ', 'ℤ', 'ℚ', 'ℝ', 'ℂ')}
            qs, qo = set(pieces(stmt)), ops(stmt)
            for n in self.db.exact(stmt):
                rec = self.db.db.get(n)
                hs = set(pieces(rec['statement'])) if rec else set()
                # the store's structural match can match on the conclusion only; keep hits whose whole statement agrees
                consts = lambda t: {x for x in pieces(t) if IDENT.match(x) and len(x) > 1 and x[0].isupper()}
                if n != name and hs and qo <= ops(rec['statement']) and consts(stmt.rsplit(' : ', 1)[-1]) <= consts(rec['statement']) and len(qs & hs) / len(qs | hs) >= 0.4:
                    exact.append(n)
        if not exact:
            top = self.pool.iloc[chosen[0]]
            if set(pieces(stmt)) == set(pieces(top.statement)):
                exact = [top['name']]
        return {
            'statement': stmt, 'name': name, 'energy': float(Ebest[0]),
            'already_in_mathlib': exact,
            'ranked_all': [self.pool.name.values[int(ci[0, j])] for j in r1[0].argsort(descending=True)] + [self.pool.name.values[p] for p in dense_list if p not in set(ci[0].tolist())],
            'alternative_directions': alts[:4],
            'dense_top': [self.pool.name.values[p] for p in dense_list[:16]],
            'keyword_top': [self.pool.name.values[p] for p in kw_list[:16]],
            'db_keyword_hits': self.db.keyword(stmt, 8) if self.db is not None else [],
            'premises': [{'name': self.pool.name.values[p], 'p': round(probs[p], 3), 'statement': self.pool.statement.values[p],
                          'module': self.pool.file_module.values[p], 'uses': self.uses(p)} for p in chosen],
            'flow': [self.pool.name.values[p] for p in flow],
            'flow_links': [[a, b] for a, b in links],
            'tactic_sketch': tac,
            'lean_skeleton': f"theorem {name or 'goal'} {stmt} := by\n" + '\n'.join('  ' + l for l in lines),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stmt'); ap.add_argument('--name'); ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--proof-wanted', action='store_true'); ap.add_argument('--statements', default=f'{HERE}/statements.parquet')
    ap.add_argument('--out'); ap.add_argument('--pool', default=f'{HERE}/data'); ap.add_argument('--db')
    a = ap.parse_args()
    rs = Reasoner(pool_dir=a.pool, db_dir=a.db)
    if a.proof_wanted:
        import pandas as pd
        st = pd.read_parquet(a.statements)
        st = st[st.kind == 'proof_wanted']
        out = [rs.suggest(s, n, a.k) | {'module': m} for s, n, m in zip(st.statement, st.name, st.module)]
    else:
        out = [rs.suggest(a.stmt, a.name, a.k)]
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
