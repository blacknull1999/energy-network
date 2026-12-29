"""Load a trained retriever and run dense top-k search over the premise pool."""
import torch, numpy as np
from .tok import Vocab, query_text, premise_text
from .model import TextEncoder


class Retriever:
    def __init__(self, run_dir, pool):
        self.vocab = Vocab.load(f'{run_dir}/vocab.json')
        ck = torch.load(f'{run_dir}/retriever.pt', weights_only=False)
        self.L = ck['L']
        self.model = TextEncoder(len(self.vocab.itos), d=256, layers=1, max_len=self.L, out=256, n_feat=4)
        self.model.load_state_dict(ck['model']); self.model.eval()
        self.PE = torch.load(f'{run_dir}/pool_emb.pt').float()
        self.pool = pool

    @torch.no_grad()
    def encode_queries(self, stmts, names=None, bs=1024):
        toks = [query_text(s, n) for s, n in zip(stmts, names if names is not None else [None] * len(stmts))]
        ids = torch.from_numpy(self.vocab.encode_many(toks, self.L)).long()
        return torch.cat([self.model(ids[i:i + bs], torch.zeros(len(ids[i:i + bs]), dtype=torch.long)) for i in range(0, len(ids), bs)])

    @torch.no_grad()
    def topk(self, qe, k, exclude=None, self_ids=None):
        out_i, out_s = [], []
        for i in range(0, len(qe), 512):
            sc = qe[i:i + 512] @ self.PE.T
            if exclude is not None and len(exclude):
                sc[:, torch.as_tensor(exclude)] = -1e9
            if self_ids is not None:
                sid = torch.as_tensor(self_ids[i:i + 512])
                ok = sid >= 0
                sc[torch.arange(len(sid))[ok], sid[ok]] = -1e9
            s, j = sc.topk(k, dim=1)
            out_i.append(j); out_s.append(s)
        return torch.cat(out_i), torch.cat(out_s)
