import sys, pickle, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/user/lp/code'); from benchlib import metrics
from transformers import AutoModel
torch.set_num_threads(int(sys.argv[2]))
D = np.load('/home/user/lp/bench/train_data.npz'); b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb'))
m = AutoModel.from_pretrained(sys.argv[1]).eval()
@torch.inference_mode()
def emb(ids, bs=256):
    o = np.argsort(-(ids != 0).sum(1)); inv = np.empty_like(o); inv[o] = np.arange(len(o)); out = []
    for i in range(0, len(ids), bs):
        x = torch.from_numpy(ids[o[i:i + bs]]).long(); x = x[:, :int((x != 0).sum(1).max())]; a = (x != 0).long()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            h = m(input_ids=x, attention_mask=a).last_hidden_state
        af = a.unsqueeze(-1).float(); out.append(F.normalize((h.float() * af).sum(1) / af.sum(1), dim=-1).numpy())
    return np.concatenate(out)[inv]
rows = [r for r in b['valid'] if r['A']]
need = np.unique(np.concatenate([r['cand'] for r in rows]))
PE = np.zeros((len(D['P']), 384), np.float32); PE[need] = emb(D['P'][need])
QE = emb(D['Q'][np.array([r['pid'] for r in rows])])
tops = [r['cand'][np.argsort(-(PE[r['cand']] @ q))[:64]].tolist() for q, r in zip(QE, rows)]
print(sys.argv[1], metrics(tops, [r['A'] for r in rows]))
