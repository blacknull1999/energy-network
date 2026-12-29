"""Train LiquidLM from scratch on (long proof -> short proof) pairs.
Sequence: <bos> statement ':= by' long_proof <sep> short_proof <eos>; loss only on the short part.
Pairs: real Lean-verified pairs (data/pairs_real.jsonl, from shorten.py) + synthetic bloating of
verified-concise proofs (re-sampled every time, so the model never sees the same bloat twice)."""
import json, math, os, random, sys, time, argparse, csv
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizers import Tokenizer
from model import LiquidLM, CONFIGS, Config
from common import clean_proof
from synth import bloat
from difffmt import number, make_ops

BOS, EOS, SEP, PAD = 1, 2, 3, 0

FMT = 'full'
def encode_pair(tk, statement, src, tgt, max_len):
    if FMT == 'diff':
        src, tgt = number(src), make_ops(src, tgt)
    a = tk.encode(statement + ' := by\n' + src).ids
    b = tk.encode(tgt).ids
    if len(a) + len(b) + 3 > max_len:
        return None
    x = [BOS] + a + [SEP] + b + [EOS]
    start = len(a) + 2            # first target position in x
    return x, start

class Data:
    def __init__(self, tk, max_len, real_path, raw_path, synth_frac, seed=0):
        self.tk, self.max_len, self.rng = tk, max_len, random.Random(seed)
        self.real, self.concise = [], []
        if real_path and os.path.exists(real_path):
            for l in open(real_path):
                r = json.loads(l)
                if r.get('short_proof') is None: continue
                if r['short_len'] < r['clean_len']:
                    self.real.append((r['statement'], r['clean_proof'], r['short_proof']))
                self.concise.append((r['statement'], r['short_proof']))
        seen = {s for s, _ in self.concise}
        for l in open(raw_path):
            r = json.loads(l)
            if r['statement'] in seen: continue
            self.concise.append((r['statement'], clean_proof(r['proof'])))
        self.synth_frac = synth_frac if self.real else 1.0
        print(f'data: real pairs {len(self.real)}, concise proofs for synthesis {len(self.concise)}', flush=True)

    def sample(self):
        while True:
            u = self.rng.random()
            if u < 1 - self.synth_frac:
                st, s, t = self.rng.choice(self.real)
                if self.rng.random() < 0.3:          # bloat the real long proof further
                    s = bloat(st, s, self.rng) or s
            else:
                st, t = self.rng.choice(self.concise)
                if self.rng.random() < 0.07:
                    s = t                              # identity: nothing to remove
                else:
                    s = bloat(st, t, self.rng)
                    if s is None: continue
            e = encode_pair(self.tk, st, s, t, self.max_len)
            if e: return e

    def batch(self, tok_budget):
        exs = [self.sample() for _ in range(64)]
        exs.sort(key=lambda e: len(e[0]))
        # take a contiguous run that fits the token budget
        i = self.rng.randrange(len(exs))
        out = [exs[i]]; j = i + 1; k = i - 1
        while True:
            L = max(len(e[0]) for e in out)
            if j < len(exs) and (len(out) + 1) * max(L, len(exs[j][0])) <= tok_budget:
                out.append(exs[j]); j += 1
            elif k >= 0 and (len(out) + 1) * L <= tok_budget:
                out.append(exs[k]); k -= 1
            else:
                break
        T = max(len(e[0]) for e in out)
        x = torch.full((len(out), T), PAD); m = torch.zeros(len(out), T)
        for r, (seq, st) in enumerate(out):
            x[r, :len(seq)] = torch.tensor(seq)
            m[r, st - 1:len(seq) - 1] = 1          # predict positions st..end from st-1..end-1
        return x, m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='small')
    ap.add_argument('--out', default='ckpt/small')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--tok_budget', type=int, default=6144)
    ap.add_argument('--max_len', type=int, default=1024)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--real', default='data/pairs_real.jsonl')
    ap.add_argument('--raw', default='data/raw.jsonl')
    ap.add_argument('--synth_frac', type=float, default=0.5)
    ap.add_argument('--init', default='')
    ap.add_argument('--save_every', type=int, default=250)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reload_every', type=int, default=0)
    ap.add_argument('--format', default='full', choices=['full', 'diff'])
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    global FMT; FMT = a.format
    os.makedirs(a.out, exist_ok=True)
    tk = Tokenizer.from_file('data/tokenizer.json')
    cfg = CONFIGS[a.config]
    model = LiquidLM(cfg)
    step0 = 0
    if a.init:
        sd = torch.load(a.init, map_location='cpu')
        model.load_state_dict(sd['model'])
    resume = os.path.join(a.out, 'last.pt')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    if os.path.exists(resume):
        sd = torch.load(resume, map_location='cpu')
        model.load_state_dict(sd['model']); opt.load_state_dict(sd['opt']); step0 = sd['step']
        print('resumed at', step0)
    print(f'{a.config}: {model.n_params()/1e6:.2f}M params', flush=True)
    data = Data(tk, a.max_len, a.real, a.raw, a.synth_frac, seed=a.seed + step0)
    logf = open(os.path.join(a.out, 'log.csv'), 'a'); lw = csv.writer(logf)
    t0 = time.time(); ema = None; ntok = 0
    for step in range(step0, a.steps):
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / a.steps))))
        for g in opt.param_groups: g['lr'] = lr
        if a.reload_every and step > step0 and step % a.reload_every == 0:
            data = Data(tk, a.max_len, a.real, a.raw, a.synth_frac, seed=a.seed + step)
        x, m = data.batch(a.tok_budget)
        logits = model(x[:, :-1])
        loss = (F.cross_entropy(logits.reshape(-1, cfg.vocab), x[:, 1:].reshape(-1), reduction='none') * m[:, :-1].reshape(-1)).sum() / m.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ntok += x.numel()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        lw.writerow([step, f'{loss.item():.4f}', f'{ema:.4f}', f'{lr:.2e}', x.shape[0], x.shape[1], int(time.time() - t0)]); logf.flush()
        if step % 25 == 0:
            el = time.time() - t0
            print(f'step {step} loss {loss.item():.3f} ema {ema:.3f} lr {lr:.1e} bs {tuple(x.shape)} tok/s {ntok/el:.0f} elapsed {el/60:.1f}m', flush=True)
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step + 1, 'config': a.config, 'format': a.format}, resume + '.tmp')
            os.replace(resume + '.tmp', resume)
    torch.save({'model': model.state_dict(), 'config': a.config, 'step': a.steps, 'format': a.format}, os.path.join(a.out, 'final.pt'))

if __name__ == '__main__':
    main()
