"""Fine-tune MiniLM-L6 as a premise bi-encoder: masked contrastive loss (LeanPremise) + hard structural negatives (DAPS-style).
Usage: train_enc.py <out_dir> <minutes> [threads]"""
import sys, os, time, math, pickle, numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel
OUT, MIN = sys.argv[1], float(sys.argv[2]); TH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
torch.set_num_threads(TH); SEED = int(os.environ.get('SEED', 0)); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
os.makedirs(OUT, exist_ok=True)
D = np.load('/home/user/lp/bench/train_data.npz')
P, Q, mcode = torch.from_numpy(D['P']).long(), torch.from_numpy(D['Q']).long(), D['mcode']
train = D['split_train']
gt = pickle.load(open('/home/user/lp/bench/gt.pkl', 'rb'))['A']
# module -> premise ids, for structural negatives (premises from the same files as the positives)
order = np.argsort(mcode, kind='stable'); starts = np.searchsorted(mcode[order], np.arange(mcode.max() + 2))
def same_module(p):
    m = mcode[p]; a, b = starts[m], starts[m + 1]
    return order[rng.integers(a, b)]
m = AutoModel.from_pretrained(f'{OUT}/ckpt' if os.path.exists(f'{OUT}/ckpt/config.json') else '/home/user/lp/models/minilm6')
B, NH, SCALE = 32, 2, 20.0
opt = torch.optim.AdamW(m.parameters(), lr=float(os.environ.get('LR', 1e-4)), weight_decay=0.01)
total_est = int(MIN * 60 / 2.3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / int(os.environ.get('WARM', 300))) * max(0.05, 1 - s / max(total_est, 1)))


def embed(ids):
    ids = ids[:, :int((ids != 0).sum(1).max())]
    att = (ids != 0).long()
    h = m(input_ids=ids, attention_mask=att).last_hidden_state
    a = att.unsqueeze(-1).float()
    return F.normalize((h * a).sum(1) / a.sum(1).clamp(min=1), dim=-1)


t0 = time.time(); step = 0; ep = 0; log = open(f'{OUT}/log.txt', 'a')
while time.time() - t0 < MIN * 60:
    rng.shuffle(train); ep += 1
    for b0 in range(0, len(train) - B, B):
        qi = train[b0:b0 + B]
        pos = np.array([rng.choice(gt[q]) for q in qi])
        hard = []
        for q in qi:
            g = gt[q]
            for _ in range(NH):
                c = same_module(rng.choice(g)) if rng.random() < 0.7 else same_module(q)
                hard.append(c)
        cand = np.concatenate([pos, np.array(hard)])
        mask = torch.zeros(B, len(cand), dtype=torch.bool)
        for i, q in enumerate(qi):
            gs = set(gt[q].tolist()) | {q}
            for j, c in enumerate(cand):
                if j != i and c in gs:
                    mask[i, j] = True
        qe = embed(Q[qi]); ce = embed(P[cand])
        logits = (qe @ ce.T * SCALE).masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(B))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); step += 1
        if step % 25 == 0:
            print(f'ep {ep} step {step} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s', file=log, flush=True)
        if step % 400 == 0:
            m.save_pretrained(f'{OUT}/ckpt')
        if time.time() - t0 > MIN * 60:
            break
m.save_pretrained(f'{OUT}/ckpt'); print('done', step, file=log, flush=True)
