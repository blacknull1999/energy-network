"""Enso-style inference: Langevin dynamics on candidate-selection logits under the chain energy."""
import torch


def langevin_select(model, g, c, s, dt, n_chains=8, steps=30, lr=0.5, noise=0.3, init_scale=1.0, seed=0, init_override=None):
    """Returns final selection probabilities (B,K), energy of best chain (B,), per-candidate scores r (B,K)."""
    gen = torch.Generator().manual_seed(seed)
    B, K, d = c.shape
    rep = lambda x: x.repeat_interleave(n_chains, 0)
    g2, c2, s2, dt2 = rep(g), rep(c), rep(s), rep(dt)
    prior = s2.mean(-1) if init_override is None else rep(init_override)
    z = (init_scale * prior + noise * torch.randn(s2.shape[:2], generator=gen)).detach()
    for t in range(steps):
        temp = 1.0 - t / steps
        z.requires_grad_(True)
        m = torch.sigmoid(z)
        E, r, _, _ = model(g2, c2, s2, dt2, m)
        grad, = torch.autograd.grad(E.sum(), z)
        z = (z - lr * grad + noise * temp * torch.randn(z.shape, generator=gen)).detach()
    with torch.no_grad():
        m = torch.sigmoid(z)
        E, r, _, _ = model(g2, c2, s2, dt2, m)
        E = E.view(B, n_chains); m = m.view(B, n_chains, K); r = r.view(B, n_chains, K)
        w = torch.softmax(-E, 1)  # Boltzmann weights over chains
        m_avg = (w.unsqueeze(-1) * m).sum(1)
        best = E.argmin(1)
        r_best = r[torch.arange(B), best]
    return m_avg, E.min(1).values, r_best


def langevin_chains(model, g, c, s, dt, n_chains=8, steps=30, lr=0.5, noise=0.1, init=None, seed=0):
    """All chains for one goal (B=1): selection probabilities (n_chains,K) and energies (n_chains,). Used to offer several
    low-energy proof directions instead of a single ranking."""
    gen = torch.Generator().manual_seed(seed)
    rep = lambda x: x.repeat_interleave(n_chains, 0)
    g2, c2, s2, dt2 = rep(g), rep(c), rep(s), rep(dt)
    prior = rep(init) if init is not None else s2.mean(-1)
    z = (prior + noise * torch.randn(prior.shape, generator=gen) * 3).detach()
    for t in range(steps):
        temp = 1.0 - t / steps
        z.requires_grad_(True)
        E, _, _, _ = model(g2, c2, s2, dt2, torch.sigmoid(z))
        grad, = torch.autograd.grad(E.sum(), z)
        z = (z - lr * grad + noise * temp * torch.randn(z.shape, generator=gen)).detach()
    with torch.no_grad():
        m = torch.sigmoid(z)
        E, r, _, _ = model(g2, c2, s2, dt2, m)
    return m, E, r

