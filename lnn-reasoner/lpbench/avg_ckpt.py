import sys, glob, torch
from transformers import AutoModel
ws = sorted(glob.glob(sys.argv[1] + '/w_*.pt'), key=lambda x: int(x.split('_')[-1][:-3]))
sds = [torch.load(w) for w in ws]
avg = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0]}
m = AutoModel.from_pretrained('/home/user/lp/enc1/ckpt'); m.load_state_dict(avg); m.save_pretrained(sys.argv[2] + '/ckpt')
last = AutoModel.from_pretrained('/home/user/lp/enc1/ckpt'); last.load_state_dict(sds[-1]); last.save_pretrained(sys.argv[3] + '/ckpt')
print('averaged', ws)
