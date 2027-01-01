"""Load model_v2_fp8 (float8 e4m3 weights, one scale per row) back into a normal transformers model.
Usage: from load_fp8 import load_fp8; m = load_fp8('model_v2_fp8', dtype=torch.float16)"""
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel
def load_fp8(path, dtype=torch.float16):
    q = load_file(f'{path}/model_fp8.safetensors'); sd = {}
    for k, v in q.items():
        if k.endswith('.scale'):
            continue
        sd[k] = (v.float() * q[k + '.scale'].unsqueeze(1)) if k + '.scale' in q else v.float()
    m = AutoModel.from_config(AutoConfig.from_pretrained(path)); m.load_state_dict(sd, strict=False)
    return m.to(dtype).eval()
