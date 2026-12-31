import torch, numpy as np, time
from transformers import AutoTokenizer, AutoModel


class Enc:
    def __init__(self, path, max_len=512, threads=4):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModel.from_pretrained(path).eval()
        self.max_len = max_len

    @torch.inference_mode()
    def encode(self, texts, bs=64, log=0):
        order = np.argsort([len(t) for t in texts])[::-1]
        out = np.zeros((len(texts), self.m.config.hidden_size), dtype=np.float32)
        t0 = time.time()
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            b = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
            h = self.m(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = torch.nn.functional.normalize(e, dim=-1).numpy()
            if log and (i // bs) % log == 0:
                print(f'{i}/{len(texts)} {time.time() - t0:.0f}s', flush=True)
        return out
