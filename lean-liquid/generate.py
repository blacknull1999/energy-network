"""Shorten a Lean proof with a trained LiquidLM: greedy and sampled candidates."""
import torch, torch.nn.functional as F, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizers import Tokenizer
from model import LiquidLM, CONFIGS
from difffmt import number, apply_ops
BOS, EOS, SEP = 1, 2, 3

class Shortener:
    def __init__(self, ckpt, tok='data/tokenizer.json', threads=4):
        torch.set_num_threads(threads)
        sd = torch.load(ckpt, map_location='cpu')
        self.model = LiquidLM(CONFIGS[sd['config']]).eval()
        self.model.load_state_dict({k: v.float() for k, v in sd['model'].items()})
        self.tk = Tokenizer.from_file(tok)
        self.fmt = sd.get('format', 'full')

    @torch.no_grad()
    def generate(self, statement, proof, n=1, temperature=0.0, top_p=0.95, max_new=None, max_prompt=3000):
        src = number(proof) if self.fmt == 'diff' else proof
        ids = [BOS] + self.tk.encode(statement + ' := by\n' + src).ids + [SEP]
        if len(ids) > max_prompt:
            return []
        plen = len(self.tk.encode(proof).ids)
        max_new = max_new or (int(0.6 * plen) + 40 if self.fmt == 'diff' else int(1.1 * plen) + 16)
        x = torch.tensor([ids] * n)
        logits, state, pos = self.model.prefill(x)
        out = [[] for _ in range(n)]; done = [False] * n
        for t in range(max_new):
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                p = F.softmax(logits / temperature, -1)
                sp, si = p.sort(-1, descending=True)
                cs = sp.cumsum(-1); sp[cs - sp > top_p] = 0
                nxt = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)).squeeze(-1)
            for i in range(n):
                if not done[i]:
                    if nxt[i].item() == EOS: done[i] = True
                    else: out[i].append(nxt[i].item())
            if all(done): break
            logits = self.model.step(nxt.view(n, 1), state, pos); pos += 1
        texts = [self.tk.decode(o) for o, d in zip(out, done) if d]
        if self.fmt == 'diff':
            texts = [apply_ops(proof, t) for t in texts]
            texts = [t for t in texts if t]
        return texts
