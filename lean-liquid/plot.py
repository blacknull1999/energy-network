"""Training curves (EMA of the loss on the short-proof tokens) for the three training stages."""
import csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
runs = [('logs/small_p1.csv', 'stage 1: synthetic pairs, full rewrite', 0),
        ('logs/small_p2.csv', 'stage 2: real + synthetic, full rewrite', None),
        ('logs/small_diff.csv', 'stage 3: real + synthetic, line-edit format', None)]
fig, ax = plt.subplots(figsize=(8, 4.5))
offsets = [0, 500, 1000]   # stage 2 starts from stage-1 step 500, stage 3 from stage-2 step 500
for (path, label, _), off in zip(runs, offsets):
    rows = [r for r in csv.reader(open(path))]
    rows = [r for r in rows if int(r[0]) < 500 or off == 0 and int(r[0]) < 500]
    ax.plot([int(r[0]) + off for r in rows], [float(r[2]) for r in rows], label=label)
ax.set_xlabel('optimizer step (all stages, ~6,000 tokens per step)')
ax.set_ylabel('loss on short-proof tokens (EMA)'); ax.set_yscale('log'); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig('training_curve.png', dpi=130)
print('saved')
