"""v2 training (tinyasr-style recipe on CPU): bf16 autocast (AMX), length-bucketed batches, warmup then linear decay to ~0,
resumable checkpoints, keep the last checkpoints for averaging. Data: 420k proof states (mathlib-tactics) + v1 root statements.
Usage: train_v2.py <out_dir> <epochs> [threads] [max_steps_for_benchmark]"""
import sys, os, time, pickle, glob, numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel
OUT = sys.argv[1]; EPOCHS = float(sys.argv[2]); TH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
BENCH = int(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.set_num_threads(TH); os.makedirs(OUT, exist_ok=True)
B, NH, SCALE, PEAK, WARM = 64, 2, 20.0, float(os.environ.get('PEAK', 1e-4)), 300
D = np.load('/home/user/lp/bench/train_data.npz')
P = torch.from_numpy(D['P']).long(); mcode = D['mcode']
gt = pickle.load(open('/home/user/lp/bench/gt.pkl', 'rb'))['A']
Qs = np.load('/home/user/lp/v2/Q_states.npy'); poss = pickle.load(open('/home/user/lp/v2/pos_states.pkl', 'rb'))
root = np.concatenate([D['split_train'], D['split_rr']])
Qall = np.concatenate([Qs, D['Q'][root]]); POS = poss + [gt[q].astype(np.int32) for q in root]
SELF = np.concatenate([np.full(len(Qs), -1), root])  # a root query must not see itself as a negative
N = len(Qall); lens = (Qall != 0).sum(1)
rng0 = np.random.default_rng(1234)
def epoch_batches(ep):
    r = np.random.default_rng(1000 + ep); perm = r.permutation(N); CH = B * 64
    bs = []
    for i in range(0, N - CH + 1, CH):
        c = perm[i:i + CH]; c = c[np.argsort(lens[c])]
        bs += [c[j:j + B] for j in range(0, CH, B)]
    r.shuffle(bs); return bs
steps_per_epoch = len(epoch_batches(0)); TOTAL = int(EPOCHS * steps_per_epoch)
order = np.argsort(mcode, kind='stable'); starts = np.searchsorted(mcode[order], np.arange(mcode.max() + 2))
src = f'{OUT}/state.pt' if os.path.exists(f'{OUT}/state.pt') else None
m = AutoModel.from_pretrained('/home/user/lp/enc1/ckpt')
opt = torch.optim.AdamW(m.parameters(), lr=PEAK, weight_decay=0.01)
lam = lambda s: min(1.0, (s + 1) / WARM) * max(0.01, 1 - s / TOTAL)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
step = 0
if src:
    st = torch.load(src, weights_only=False); m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); step = st['step']
print('N', N, 'steps/epoch', steps_per_epoch, 'total', TOTAL, 'resume at', step, flush=True)
def embed(ids):
    ids = ids[:, :int((ids != 0).sum(1).max())]; att = (ids != 0).long()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        h = m(input_ids=ids, attention_mask=att).last_hidden_state
    a = att.unsqueeze(-1).float(); h = h.float()
    return F.normalize((h * a).sum(1) / a.sum(1).clamp(min=1), dim=-1)
log = open(f'{OUT}/log.txt', 'a'); t0 = time.time(); m.train()
while step < TOTAL:
    ep = step // steps_per_epoch; bs = epoch_batches(ep)
    rng = np.random.default_rng(step)
    for qi in bs[step % steps_per_epoch:]:
        pos = np.array([rng.choice(POS[i]) for i in qi])
        hard = []
        for i in qi:
            for _ in range(NH):
                p = rng.choice(POS[i]); mm = mcode[p]; hard.append(order[rng.integers(starts[mm], starts[mm + 1])])
        cand = np.concatenate([pos, np.array(hard)])
        mask = torch.zeros(len(qi), len(cand), dtype=torch.bool)
        for r_, i in enumerate(qi):
            gs = set(POS[i].tolist()); gs.add(int(SELF[i]))
            for j, c in enumerate(cand):
                if j != r_ and c in gs:
                    mask[r_, j] = True
        qe = embed(torch.from_numpy(Qall[qi]).long()); ce = embed(P[cand])
        loss = F.cross_entropy((qe @ ce.T * SCALE).masked_fill(mask, -1e4), torch.arange(len(qi)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); step += 1
        if step % 25 == 0:
            print(f'step {step}/{TOTAL} ep {ep} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s', file=log, flush=True)
        if BENCH and step >= BENCH:
            print('bench s/step', (time.time() - t0) / step, flush=True); sys.exit()
        if step % 500 == 0 or step == TOTAL:
            torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step}, f'{OUT}/state.pt.tmp'); os.replace(f'{OUT}/state.pt.tmp', f'{OUT}/state.pt')
        if step % 1000 == 0 and step > 0.8 * TOTAL or step == TOTAL:
            torch.save(m.state_dict(), f'{OUT}/w_{step}.pt')
            ws = sorted(glob.glob(f'{OUT}/w_*.pt'), key=lambda x: int(x.split('_')[-1][:-3]))
            for w in ws[:-5]:
                os.remove(w)
        if step >= TOTAL:
            break
print('done', step, file=log, flush=True)
