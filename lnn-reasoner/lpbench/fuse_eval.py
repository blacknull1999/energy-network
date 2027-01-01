"""Linear graph fusion used for v1/v2 'graph' results: score = 20*(dense - max dense) + w·(tfidf, log1p co, log1p dep, same_file, pop, module_prefix),
weights chosen on valid. Usage: fuse_eval.py <rerank_out_dir>"""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/home/user/lp/code'); from benchlib import metrics
b = pickle.load(open('/home/user/lp/bench/bench.pkl', 'rb')); rb = {k: [r for r in b[k] if r['A']] for k in ['test', 'valid']}
d = pickle.load(open(sys.argv[1] + '/feats.pkl', 'rb')); R = pickle.load(open(sys.argv[1] + '/ranks.pkl', 'rb'))
W = np.array([0, .5, 2, 1, .3, .2]) if len(sys.argv) < 3 else np.array(json.loads(sys.argv[2]))
def run(split, W):
    X, y, C = d[split]; tops = []
    for x, c, r in zip(X, C, rb[split]):
        f = np.stack([x[:, 3], np.log1p(x[:, 5]), np.log1p(x[:, 6]), x[:, 9], x[:, 8], x[:, 10]], 1)
        s = x[:, 1] * 20 + f @ W; t = c[np.argsort(-s)].tolist()
        t += [p for p in R[split]['dense'][r['name']] if p not in set(t)]
        tops.append(t)
    return metrics(tops, [r['A'] for r in rb[split]])
if __name__ == '__main__':
    out = {s: run(s, W) for s in ['valid', 'test']}
    print(json.dumps(out))
