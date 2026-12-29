# lean-liquid: a small liquid neural network that shortens Lean 4 proofs

Input: a Lean 4 theorem with a (long) proof. Output: a shorter proof of the same statement, checked by Lean.
Inspired by ProofOptimizer (Gu et al., Meta FAIR, arXiv 2510.15700, a 7B model). This project trains a
~17M-parameter liquid network from scratch on CPU.

## Layout
```
model.py        LiquidLM: liquid time-constant (LTC/CfC) recurrent blocks + 3 attention blocks (hybrid, LFM2-like)
csrc/scan.cpp   C++ (OpenMP) linear-recurrence scan with backward, used by the liquid blocks
scan_ext.py     builds/loads the C++ scan (falls back to a log-space parallel scan in model.py)
tok.py          trains the 8192-token byte-level BPE tokenizer -> data/tokenizer.json
collect.py      gathers proofs from the sources below -> data/raw.jsonl, data/test_po.jsonl, data/test_extra.jsonl
synth.py        synthetic 'bloating' of verified proofs (verbose-prover style) for extra training pairs
repl.py         Lean REPL wrapper (Mathlib imported once, each candidate checked in ~0.2-2 s)
shorten.py      symbolic Lean-verified shortener: makes real (long -> short) pairs and is the symbolic baseline
train.py        training (stage 1: synthetic pairs; stage 2: real + synthetic)
generate.py     greedy / sampled generation with O(1)-per-token recurrent state
evaluate.py     shortens the ProofOptimizer demo problems and checks every candidate with Lean
setup.sh        installs Lean 4.21.0, Mathlib v4.21.0 (prebuilt cache) and the REPL
```
summarize.py    tables in results/summary.txt; plot.py draws training_curve.png from logs/
weights/        trained weights (float16, model only): liquid17m_full_rewrite.pt (main), liquid17m_line_edit.pt
data/           tokenizer.json, test sets, real Lean-verified pairs (pairs_real.jsonl), raw corpus (raw.jsonl.gz)
results/        per-problem outputs and verdicts; results_summary.json; summary.txt
logs/           training loss per step (csv) and run logs
```

## Model
`LiquidLM` 'small': 17.25M parameters, vocab 8192 (tied embeddings), d=320, 10 blocks:
7 liquid blocks (d_inner 640, input-dependent time constant through a rank-40 projection, causal conv k=4,
gated output) and 3 attention blocks (layers 2, 5, 8; 5 heads, RoPE) for exact copying; SwiGLU MLP 896 in every block.
Liquid block, per channel: a_t = exp(-dt(x_t) * (1/tau + f(x_t))), h_t = a_t h_{t-1} + (1 - a_t) u_t
(closed form of the LTC ODE with an input-dependent time constant). Training uses a parallel scan; generation
keeps one state vector per liquid block, so cost per token does not grow with length (attention keeps a KV cache).
Other sizes in model.py: tiny 9.2M, medium 23.6M, base 85M.

## Data
- Training proofs: 29,750 DeepSeek-Prover-V1.5 proofs of Lean Workbook problems (github mike1729/goedel-workbook-lean427),
  DeepSeek-Prover-V2 miniF2F *valid* solutions (221), Seed-Prover IMO proofs (115). miniF2F *test* names are removed.
- Real pairs: `shorten.py` (Lean-checked) on 364 of these proofs -> 307 compile on Lean 4.21 / Mathlib v4.21.0, 246 got shorter.
- Synthetic pairs: `synth.py` makes a verified proof verbose (wrap in `have h_main`, nested haves, unused haves,
  no-op `<;>` tails, extra nlinarith hints, `try` blocks); the model learns to undo it. The target is always a
  Lean-accepted proof.
- Test: ProofOptimizer demo (github proof-optimizer/proof-optimizer.github.io, data/*.js): 194 miniF2F, 74 Putnam,
  4 IMO, each with the original Goedel-Prover-V2 proof and ProofOptimizer's shortened proof.

## Results (miniF2F, 193 proofs that compile here; length = Lean tokens, comments ignored)
See results/summary.txt. Mean length of the original proofs: 350.

| method | mean length | mean per-proof reduction | proofs shortened |
|---|---|---|---|
| ProofOptimizer 7B (their published outputs, iterative + RL) | 82 | 87.5% | 193 |
| symbolic Lean-only shortener (shorten.py, <=60 checks) | 285 | 50.6% | 165 |
| LiquidLM 17M, greedy, 1 try | 343 | 13.7% (valid on 14.5%) | 28 |
| LiquidLM 17M, best of greedy + 8 samples, Lean-checked | 336 | 23.7% | 49 |

ProofOptimizer reports 63.2% single-try success on miniF2F with its 7B model. The 17M model, trained on CPU for
about 1,000 steps (~6M tokens), is far below that and does not beat the symbolic shortener on any problem.
The line-edit variant was worse (0% greedy success on 69 problems) and was stopped.

Putnam (results/summary_putnam_imo.txt): 63 of 74 original proofs compile here; mean length 1,438.
ProofOptimizer 7B: -56.0% per proof; symbolic shortener: -8.0% (40 shortened); LiquidLM best of 1+4: -1.5% (1 shortened;
15 inputs are longer than the 3,000-token prompt limit). IMO (4 files): not evaluated; two were written for Mathlib 4.14 and
do not compile on v4.21.0, and the helper lemmas of the other two take more than 10 minutes to check once on this CPU.

## Rerun
```
bash setup.sh                       # Lean, Mathlib cache, REPL, sources
python3 collect.py && python3 tok.py
python3 shorten.py data/shorten_in.jsonl data/pairs_real.jsonl --workers 4      # real pairs (slow: ~5 proofs/min on 4 cores)
python3 train.py --config small --out ckpt/p1 --steps 500 --synth_frac 1.0 --real none --lr 2e-3
python3 train.py --config small --out ckpt/p2 --init ckpt/p1/last.pt --steps 500 --lr 1e-3 --synth_frac 0.6
python3 shorten.py data/test_minif2f.jsonl results/results_symbolic_minif2f.jsonl --workers 4   # symbolic baseline
python3 evaluate.py --ckpt weights/liquid17m_full_rewrite.pt --out results/model.jsonl --split minif2f --samples 8
python3 summarize.py --model results/model.jsonl
python3 evaluate.py --ckpt weights/liquid17m_full_rewrite.pt --test data/test_putnam_imo.jsonl --split all --out results/putnam.jsonl --samples 4
```
Shorten one proof: `python3 -c "from generate import Shortener; S=Shortener('weights/liquid17m_full_rewrite.pt'); print(S.generate(statement, proof, n=8, temperature=0.8))"`,
then check each candidate with `repl.Repl(header).check(...)`.

## Files not in git
- `weights/*.pt` and the training checkpoints `ckpt/small_*/last.pt` are stored with Git LFS (`git lfs pull`, or `python3 ../scripts/fetch_assets.py lean-liquid`).
- Third-party proof data (`data/raw.jsonl.gz`, `shorten_in.jsonl.gz`, `pairs_real.jsonl`, `test_*.jsonl`) and per-problem
  results (`results/*.jsonl`) are not redistributed, because their sources state no license that allows it.
  Rebuild: `bash setup.sh`, `python3 collect.py`, `python3 make_splits.py` (uses `data/ids/shorten_in_ids.txt` to pick the
  same 3,536 proofs), then `python3 shorten.py data/shorten_in.jsonl data/pairs_real.jsonl --workers 4`.
- Lean, Mathlib and the source repos are not shipped; setup.sh downloads them.
