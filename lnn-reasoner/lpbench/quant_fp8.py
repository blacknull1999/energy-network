"""Store the v2 encoder in float8 (per-output-row scale), and write a dequantized fp32 copy for evaluation.
Usage: quant_fp8.py <src_model> <fp8_out_dir> <dequant_out_dir> <e4m3|e5m2>"""
import sys, os, json, torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer
src, out8, outd, kind = sys.argv[1:5]
dt, fmax = (torch.float8_e4m3fn, 448.0) if kind == 'e4m3' else (torch.float8_e5m2, 57344.0)
m = AutoModel.from_pretrained(src, dtype=torch.float32); sd = m.state_dict(); q = {}; deq = {}
for k, w in sd.items():
    if w.dim() == 2:  # Linear weights and embedding tables: one scale per row
        s = (w.abs().amax(1, keepdim=True) / fmax).clamp(min=1e-12)
        w8 = (w / s).to(dt); q[k] = w8; q[k + '.scale'] = s.squeeze(1).float(); deq[k] = w8.float() * s
    else:  # biases and LayerNorm stay float16
        q[k] = w.half(); deq[k] = w.half().float()
os.makedirs(out8, exist_ok=True); save_file({k: v.contiguous() for k, v in q.items()}, f'{out8}/model_fp8.safetensors', metadata={'format': kind})
m.config.save_pretrained(out8); AutoTokenizer.from_pretrained(src).save_pretrained(out8)
m.load_state_dict(deq); os.makedirs(outd + '/ckpt', exist_ok=True); m.save_pretrained(outd + '/ckpt')
err = max(((sd[k] - deq[k]).abs().max() / sd[k].abs().max()).item() for k in sd if sd[k].dim() == 2)
print(kind, 'size MB', os.path.getsize(f'{out8}/model_fp8.safetensors') / 1e6, 'max rel err', err)
