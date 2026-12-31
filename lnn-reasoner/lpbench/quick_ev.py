import sys, numpy as np, pickle, torch, torch.nn.functional as F
from transformers import AutoModel
torch.set_num_threads(1)
D = np.load('/home/user/lp/bench/train_data.npz'); gt = pickle.load(open('/home/user/lp/bench/gt.pkl', 'rb'))['A']
ev = D['split_ev'][:300]; rng = np.random.default_rng(1)
pos = np.unique(np.concatenate([gt[q] for q in ev])); neg = rng.choice(len(D['P']), 4000, replace=False)
C = np.unique(np.concatenate([pos, neg]))
m = AutoModel.from_pretrained(sys.argv[1]).eval()
@torch.inference_mode()
def emb(ids):
    out = []
    for i in range(0, len(ids), 128):
        x = torch.from_numpy(ids[i:i + 128]).long(); x = x[:, :int((x != 0).sum(1).max())]; a = (x != 0).long()
        h = m(input_ids=x, attention_mask=a).last_hidden_state; af = a.unsqueeze(-1).float()
        out.append(F.normalize((h * af).sum(1) / af.sum(1), dim=-1).numpy())
    return np.concatenate(out)
PE = emb(D['P'][C]); QE = emb(D['Q'][ev])
r16 = []
for q, e in zip(ev, QE):
    s = PE @ e; s[C == q] = -9; top = set(C[np.argsort(-s)[:16]].tolist()); g = set(gt[q].tolist())
    r16.append(len(g & top) / len(g))
print('proxy R@16 (300 ev thms, 4k random distractors)', np.mean(r16))
