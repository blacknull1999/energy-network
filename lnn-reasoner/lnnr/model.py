"""Models: text dual encoder (retriever), CfC liquid cell, chain-energy model, tactic-sketch decoder."""
import math, torch, torch.nn as nn, torch.nn.functional as F


class TextEncoder(nn.Module):
    """Token embedding + light Transformer + attention pooling -> L2-normalised vector."""

    def __init__(self, vocab_size, d=256, layers=1, heads=4, max_len=64, out=256, n_feat=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.kind = nn.Embedding(2, d)  # 0 query, 1 premise
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False) if layers > 0 else None
        self.att = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)
        self.feat = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Linear(d, d)) if n_feat else None
        self.proj = nn.Linear(d, out)

    def forward(self, ids, kind, feats=None):
        mask = ids != 0
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None] + self.kind(kind)[:, None]
        if self.tf is not None:
            x = self.tf(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        a = self.att(x).squeeze(-1).masked_fill(~mask, -1e4)
        h = (torch.softmax(a, -1).unsqueeze(-1) * x).sum(1)
        if self.feat is not None and feats is not None:
            h = h + self.feat(feats)
        return F.normalize(self.proj(h), dim=-1)


class CfCCell(nn.Module):
    """Closed-form continuous-time cell (Hasani et al., Nature MI 2022), 'default' mode with backbone.

    h(t) = sigmoid(-f_a(x) * t + f_b(x)) * g(x) + (1 - sigmoid(...)) * k(x),  x = backbone([h, u]).
    The elapsed time t is an input: a premise with weight m≈0 lets almost no time pass, so the state is kept.
    """

    def __init__(self, d_in, d_h, backbone=256):
        super().__init__()
        self.bb = nn.Sequential(nn.Linear(d_in + d_h, backbone), nn.SiLU(), nn.Linear(backbone, backbone), nn.SiLU())
        self.g = nn.Linear(backbone, d_h)
        self.k = nn.Linear(backbone, d_h)
        self.fa = nn.Linear(backbone, d_h)
        self.fb = nn.Linear(backbone, d_h)

    def forward(self, u, h, t):
        x = self.bb(torch.cat([u, h], -1))
        gate = torch.sigmoid(-F.softplus(self.fa(x)) * t.unsqueeze(-1) + self.fb(x))
        new = torch.tanh(self.g(x)) * gate + torch.tanh(self.k(x)) * (1 - gate)
        # blend with previous state by elapsed time so t=0 keeps h exactly
        w = (1 - torch.exp(-3 * t)).unsqueeze(-1)
        return w * new + (1 - w) * h


class ChainEnergy(nn.Module):
    """Energy of a (soft) chain of candidate premises for a goal.

    E(m) = -sum_i m_i r_i(m) + a * ||P(h_K) - g||^2 + b * (sum m - n_hat)^2 / K
    h is produced by running a CfC over candidates in proof-flow order (dag layer), elapsed time = m_i * dt_i.
    r_i is scored from the final liquid state, so each candidate's score depends on the whole selection.
    """

    def __init__(self, d=256, d_h=256, use_cfc=True, n_s=2):
        super().__init__()
        self.use_cfc = use_cfc
        d_in = d + d + 2 + n_s
        if use_cfc:
            self.cell = CfCCell(d_in, d_h)
        else:  # ablation: DeepSets set encoder (no time dynamics)
            self.set_phi = nn.Sequential(nn.Linear(d_in, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        self.h0 = nn.Sequential(nn.Linear(d, d_h), nn.Tanh())
        self.score = nn.Sequential(nn.Linear(d_h + 2 * d + n_s, 256), nn.SiLU(), nn.Linear(256, 1))
        self.pred = nn.Sequential(nn.Linear(d_h, 256), nn.SiLU(), nn.Linear(256, d))
        self.nhat = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1))
        self.a = 1.0
        self.b = 1.0

    def state(self, g, c, s, dt, m):
        # g (B,d) c (B,K,d) s (B,K,n_s) retrieval scores, dt (B,K) layer gaps, m (B,K) selection
        B, K, _ = c.shape
        if self.use_cfc:
            h = self.h0(g)
            for i in range(K):
                u = torch.cat([m[:, i:i + 1] * c[:, i], g, m[:, i:i + 1], s[:, i], dt[:, i:i + 1]], -1)
                h = self.cell(u, h, m[:, i] * dt[:, i])
            return h
        u = torch.cat([m.unsqueeze(-1) * c, g[:, None].expand(B, K, -1), m.unsqueeze(-1), s, dt.unsqueeze(-1)], -1)
        return self.h0(g) + (m.unsqueeze(-1) * self.set_phi(u)).sum(1) / (m.sum(1, keepdim=True) + 1)

    def forward(self, g, c, s, dt, m):
        h = self.state(g, c, s, dt, m)
        B, K, _ = c.shape
        r = self.score(torch.cat([h[:, None].expand(B, K, -1), c, g[:, None].expand(B, K, -1), s], -1)).squeeze(-1)
        jepa = ((F.normalize(self.pred(h), dim=-1) - g) ** 2).sum(-1)
        nhat = F.softplus(self.nhat(g)).squeeze(-1) + 1
        size = (m.sum(1) - nhat) ** 2 / K
        E = -(m * r).sum(1) + self.a * jepa + self.b * size
        return E, r, jepa, nhat


class TacticDecoder(nn.Module):
    """CfC decoder that writes a tactic sketch conditioned on the goal and the selected premises."""

    def __init__(self, n_tac, d=256, d_h=256):
        super().__init__()
        self.emb = nn.Embedding(n_tac + 2, 64)  # + <bos>, <eos>
        self.init = nn.Sequential(nn.Linear(2 * d, d_h), nn.Tanh())
        self.cell = CfCCell(64 + 2 * d, d_h)
        self.out = nn.Linear(d_h, n_tac + 2)
        self.bos, self.eos = n_tac, n_tac + 1

    def forward(self, g, p, tac_in):
        h = self.init(torch.cat([g, p], -1))
        ctx = torch.cat([g, p], -1)
        logits = []
        one = torch.ones(g.shape[0], device=g.device)
        for i in range(tac_in.shape[1]):
            h = self.cell(torch.cat([self.emb(tac_in[:, i]), ctx], -1), h, one)
            logits.append(self.out(h))
        return torch.stack(logits, 1)

    @torch.no_grad()
    def generate(self, g, p, max_len=12):
        h = self.init(torch.cat([g, p], -1))
        ctx = torch.cat([g, p], -1)
        tok = torch.full((g.shape[0],), self.bos, dtype=torch.long)
        one = torch.ones(g.shape[0])
        seqs = []
        for _ in range(max_len):
            h = self.cell(torch.cat([self.emb(tok), ctx], -1), h, one)
            tok = self.out(h).argmax(-1)
            seqs.append(tok)
        return torch.stack(seqs, 1)
