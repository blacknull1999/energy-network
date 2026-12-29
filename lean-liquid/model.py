"""LiquidLM: a small decoder-only language model built from liquid time-constant (LTC/CfC-style)
recurrent blocks, with a few attention blocks for exact copying (hybrid layout as in Liquid AI's LFM2).

Liquid block (per channel c, time t):
    dh/dt = -(1/tau_c + f_c(x_t)) * h + (1/tau_c + f_c(x_t)) * u_c(x_t)      (LTC ODE, input-dependent time constant)
closed form over a step dt_c(x_t):
    a_t = exp(-dt_t * (1/tau + f_t)),   h_t = a_t * h_{t-1} + (1 - a_t) * u_t
Because a_t and u_t depend only on the input, the recurrence is linear in h and is computed for the whole
sequence at once with a log-space parallel scan (Heinsen 2023); generation runs it step by step in O(1)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass, field
try:
    from scan_ext import scan_ab as _fast_scan
except Exception:
    _fast_scan = None

@dataclass
class Config:
    vocab: int = 8192
    d: int = 384
    n_layers: int = 10
    attn_layers: tuple = (2, 5, 8)      # which layers are attention; the rest are liquid
    d_inner: int = 768                  # liquid state width
    rank: int = 48                      # low-rank projection for time constants
    n_heads: int = 6
    mlp: int = 1024
    conv: int = 4
    max_len: int = 4096
    dropout: float = 0.0

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w

def scan(log_a, b):
    if _fast_scan is not None:
        return _fast_scan(torch.exp(log_a), b)
    return scan_log(log_a, b)

def scan_log(log_a, b):
    """h_t = a_t h_{t-1} + b_t, h_{-1}=0, all along dim 1. log-space, sign-split."""
    A = torch.cumsum(log_a, dim=1)
    eps = 1e-30
    pos = torch.logcumsumexp(torch.log(b.clamp_min(0) + eps) - A, dim=1)
    neg = torch.logcumsumexp(torch.log((-b).clamp_min(0) + eps) - A, dim=1)
    return torch.exp(A + pos) - torch.exp(A + neg)

class Liquid(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        di = c.d_inner
        self.in_proj = nn.Linear(c.d, 2 * di, bias=False)           # u, gate z
        self.conv = nn.Conv1d(di, di, c.conv, groups=di, padding=c.conv - 1)
        self.tc_down = nn.Linear(c.d, c.rank, bias=False)           # liquid time constants
        self.tc_up = nn.Linear(c.rank, 2 * di, bias=True)           # -> dt_raw, f_raw
        self.log_inv_tau = nn.Parameter(torch.log(torch.linspace(0.001, 0.1, di)))  # base 1/tau
        self.D = nn.Parameter(torch.ones(di))
        self.out = nn.Linear(di, c.d, bias=False)
        with torch.no_grad():
            self.tc_up.bias[:di].fill_(math.log(math.e - 1))        # dt ~ 1 at init
            self.tc_up.bias[di:].fill_(-4.0)                         # small input-driven rate at init
        self.k = c.conv

    def _coeffs(self, x, u):
        dt_raw, f_raw = self.tc_up(self.tc_down(x)).chunk(2, -1)
        rate = torch.exp(self.log_inv_tau) + F.softplus(f_raw)      # 1/tau + f(x)
        log_a = -F.softplus(dt_raw) * rate
        log_a = log_a.clamp(min=-20.0)
        b = -torch.expm1(log_a) * u                                 # (1 - a) * u
        return log_a, b

    def forward(self, x):
        B, T, _ = x.shape
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        log_a, b = self._coeffs(x, u)
        h = scan(log_a, b)
        return self.out((h + self.D * u) * F.silu(z))

    def step(self, x, st):
        # x: (B,1,d); st: dict with 'conv' (B,di,k-1) and 'h' (B,di)
        u, z = self.in_proj(x).chunk(2, -1)
        cu = torch.cat([st['conv'], u.transpose(1, 2)], dim=2)      # (B,di,k)
        st['conv'] = cu[:, :, 1:]
        u = F.silu((cu * self.conv.weight.squeeze(1)).sum(-1) + self.conv.bias).unsqueeze(1)
        log_a, b = self._coeffs(x, u)
        h = torch.exp(log_a[:, 0]) * st['h'] + b[:, 0]
        st['h'] = h
        return self.out((h.unsqueeze(1) + self.D * u) * F.silu(z))

    def init_state(self, B, device):
        di = self.D.shape[0]
        return {'conv': torch.zeros(B, di, self.k - 1, device=device), 'h': torch.zeros(B, di, device=device)}

def rope(x, pos, base=10000.0):
    # x: (B,H,T,hd)
    hd = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=x.device).float() / hd))
    ang = pos[:, None].float() * inv[None]                            # (T, hd/2)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Attn(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h = c.n_heads; self.hd = c.d // c.n_heads
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.out = nn.Linear(c.d, c.d, bias=False)
        self.qn = RMSNorm(self.hd); self.kn = RMSNorm(self.hd)

    def forward(self, x, cache=None, pos0=0):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        pos = torch.arange(pos0, pos0 + T, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        if cache is not None:
            if 'k' in cache:
                k = torch.cat([cache['k'], k], 2); v = torch.cat([cache['v'], v], 2)
            cache['k'], cache['v'] = k, v
        o = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        return self.out(o.transpose(1, 2).reshape(B, T, -1))

class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c.d, 2 * c.mlp, bias=False); self.w2 = nn.Linear(c.mlp, c.d, bias=False)
    def forward(self, x):
        a, g = self.w1(x).chunk(2, -1)
        return self.w2(F.silu(g) * a)

class Block(nn.Module):
    def __init__(self, c, is_attn):
        super().__init__()
        self.is_attn = is_attn
        self.n1 = RMSNorm(c.d); self.n2 = RMSNorm(c.d)
        self.mix = Attn(c) if is_attn else Liquid(c)
        self.mlp = MLP(c)
    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))

class LiquidLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList([Block(c, i in c.attn_layers) for i in range(c.n_layers)])
        self.norm = RMSNorm(c.d)
        self.apply(self._init)
        for b in self.blocks:   # scaled residual init
            nn.init.normal_(b.mix.out.weight, std=0.02 / math.sqrt(2 * c.n_layers))
            nn.init.normal_(b.mlp.w2.weight, std=0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return F.linear(self.norm(x), self.emb.weight)   # tied output

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def prefill(self, idx):
        """run the prompt, return (logits_last, state)."""
        state = []
        x = self.emb(idx)
        B, T = idx.shape
        for b in self.blocks:
            h = b.n1(x)
            if b.is_attn:
                cache = {}
                y = b.mix(h, cache=cache, pos0=0)
                state.append(cache)
            else:
                lq = b.mix
                u, z = lq.in_proj(h).chunk(2, -1)
                ut = u.transpose(1, 2)
                uc = F.silu(lq.conv(ut)[..., :T].transpose(1, 2))
                log_a, bb = lq._coeffs(h, uc)
                hs = scan(log_a, bb)
                pad = F.pad(ut, (lq.k - 1, 0))[:, :, -(lq.k - 1):]
                state.append({'conv': pad, 'h': hs[:, -1]})
                y = lq.out((hs + lq.D * uc) * F.silu(z))
            x = x + y
            x = x + b.mlp(b.n2(x))
        return F.linear(self.norm(x[:, -1]), self.emb.weight), state, T

    @torch.no_grad()
    def step(self, tok, state, pos):
        x = self.emb(tok)            # (B,1,d)
        for b, st in zip(self.blocks, state):
            h = b.n1(x)
            y = b.mix(h, cache=st, pos0=pos) if b.is_attn else b.mix.step(h, st)
            x = x + y
            x = x + b.mlp(b.n2(x))
        return F.linear(self.norm(x[:, -1]), self.emb.weight)

CONFIGS = {
    'tiny':  Config(d=256, n_layers=8, attn_layers=(2, 5), d_inner=512, n_heads=4, mlp=640, rank=32),
    'small': Config(d=320, n_layers=10, attn_layers=(2, 5, 8), d_inner=640, n_heads=5, mlp=896, rank=40),  # ~16M
    'medium': Config(),                                                   # ~24M
    'base':  Config(d=640, n_layers=14, attn_layers=(2, 6, 10, 13), d_inner=1280, n_heads=10, mlp=1728, rank=64),
}
