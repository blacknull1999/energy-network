#!/bin/bash
# Reproduce the environment used here (Linux x86_64, CPU only).
# Needs network access to: github.com (+ release-assets.githubusercontent.com), pypi.org,
# lakecache.blob.core.windows.net (Mathlib prebuilt cache), huggingface.co (optional data).
set -e
W=${WORK:-$HOME/lean-liquid-work}; mkdir -p $W; cd $W
# 1. Python deps
python3 -m pip install -r "$(dirname "$0")/requirements.txt"
# 2. Lean 4.21.0 toolchain (elan + manual toolchain download)
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o elan-init.sh
bash elan-init.sh -y --default-toolchain none
curl -sSfL -o lean.tar.zst https://github.com/leanprover/lean4/releases/download/v4.21.0/lean-4.21.0-linux.tar.zst
python3 -c "
import zstandard,tarfile,os
with open('lean.tar.zst','rb') as f:
    tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f),mode='r|').extractall(os.path.expanduser('~/.elan/toolchains'),filter='tar')"
mv ~/.elan/toolchains/lean-4.21.0-linux ~/.elan/toolchains/leanprover--lean4---v4.21.0; rm lean.tar.zst
source ~/.elan/env; elan default leanprover/lean4:v4.21.0
# 3. Mathlib v4.21.0 (commit 308445d7985027f538e281e18df29ca16ede2ba3) with the prebuilt cache (~5 min)
git clone --depth 1 --branch v4.21.0 https://github.com/leanprover-community/mathlib4 mathlib4
(cd mathlib4 && lake exe cache get)
# 4. Lean REPL v4.21.0
git clone --depth 1 --branch v4.21.0 https://github.com/leanprover-community/repl repl
(cd repl && lake build)
# 5. Data sources
mkdir -p ext && cd ext
git clone --depth 1 https://github.com/mike1729/goedel-workbook-lean427 gwb                 # 29,750 DeepSeek-Prover-V1.5 proofs
git clone --depth 1 https://github.com/proof-optimizer/proof-optimizer.github.io po_site    # ProofOptimizer demo (test set)
git clone --depth 1 https://github.com/deepseek-ai/DeepSeek-Prover-V2 deepseek-ai_DeepSeek-Prover-V2
git clone --depth 1 https://github.com/MoonshotAI/Kimina-Prover-Preview MoonshotAI_Kimina-Prover-Preview
git clone --depth 1 https://github.com/ByteDance-Seed/Seed-Prover ByteDance-Seed_Seed-Prover
git clone --depth 1 https://github.com/Goedel-LM/Goedel-Prover-V2 Goedel-LM_Goedel-Prover-V2
mkdir -p z_ds z_kim z_seed
(cd z_ds && unzip -q ../deepseek-ai_DeepSeek-Prover-V2/minif2f-solutions.zip)
(cd z_kim && unzip -q ../MoonshotAI_Kimina-Prover-Preview/minif2f_test_solved.zip)
(cd z_seed && unzip -q ../ByteDance-Seed_Seed-Prover/SeedProver/imo.zip)
echo "export MATHLIB_DIR=$W/mathlib4 REPL_BIN=$W/repl/.lake/build/bin/repl EXT_DIR=$W/ext"
