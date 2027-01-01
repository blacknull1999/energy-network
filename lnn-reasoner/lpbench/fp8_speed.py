"""Speed and accuracy of running the v2 encoder with real float8 matmuls on CPU (torch._scaled_mm), vs fp32/bf16/fp16."""
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel
torch.set_num_threads(4)
SRC = '/mnt/project-files/lnn-reasoner/lpbench/model_v2'
class FP8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__(); w = lin.weight.data
        self.s_w = (w.abs().amax() / 448).clamp(min=1e-12)
        self.w8 = (w / self.s_w).to(torch.float8_e4m3fn).contiguous()  # (out, in); .t() gives the column-major (in, out) _scaled_mm wants
        self.b = lin.bias.data.bfloat16() if lin.bias is not None else None
    def forward(self, x):
        sh = x.shape; x2 = x.reshape(-1, sh[-1]).float()
        s_x = (x2.abs().amax() / 448).clamp(min=1e-12); x8 = (x2 / s_x).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(x8, self.w8.t(), scale_a=s_x, scale_b=self.s_w, bias=self.b, out_dtype=torch.bfloat16)
        return y.reshape(*sh[:-1], -1)
def to_fp8(m):
    for n, c in m.named_children():
        if isinstance(c, nn.Linear): setattr(m, n, FP8Linear(c))
        else: to_fp8(c)
    return m
D = np.load('/home/user/lp/bench/train_data.npz')
ids = torch.from_numpy(D['P'][:256]).long(); ids = ids[:, :int((ids != 0).sum(1).max())]; att = (ids != 0).long()
one = ids[:1, :int((ids[0] != 0).sum())]; a1 = torch.ones_like(one)
def pool(h, a): a = a.unsqueeze(-1).float(); return F.normalize((h.float() * a).sum(1) / a.sum(1), dim=-1)
m32 = AutoModel.from_pretrained(SRC, dtype=torch.float32).eval()
m16 = AutoModel.from_pretrained(SRC, dtype=torch.float16).eval()
m8 = to_fp8(AutoModel.from_pretrained(SRC, dtype=torch.bfloat16).eval())
cfg = {'fp32': (m32, None), 'bf16': (m32, torch.bfloat16), 'fp16': (m16, None), 'fp8 e4m3 (_scaled_mm)': (m8, None)}
ref = None
for k, (m, ac) in cfg.items():
    def run(x, a):
        with torch.inference_mode():
            if ac:
                with torch.autocast('cpu', dtype=ac): h = m(input_ids=x, attention_mask=a).last_hidden_state
            else: h = m(input_ids=x, attention_mask=a).last_hidden_state
        return pool(h, a)
    run(one, a1); run(ids[:32], att[:32]); t = []
    for _ in range(20):
        s = time.perf_counter(); run(one, a1); t.append(time.perf_counter() - s)
    tb = []
    for _ in range(3):
        s = time.perf_counter(); e = run(ids, att); tb.append((time.perf_counter() - s) / 256)
    ref = e if ref is None else ref; cos = (e * ref).sum(1)
    print(f'{k}: single {np.median(t)*1000:.1f} ms | batch256 {min(tb)*1000:.2f} ms/item | cos vs fp32 mean {cos.mean():.5f} min {cos.min():.5f}', flush=True)
