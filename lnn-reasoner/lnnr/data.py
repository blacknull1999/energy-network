"""Load prepared Mathlib data and make reproducible splits."""
import numpy as np, pandas as pd, os
from .tok import premise_text, query_text, Vocab


def load(data_dir):
    pool = pd.read_parquet(os.path.join(data_dir, 'pool.parquet'))
    thm = pd.read_parquet(os.path.join(data_dir, 'theorems.parquet'))
    thm['premises'] = thm.premises.map(lambda x: np.asarray(x, dtype=np.int64))
    return pool, thm


def make_splits(thm, seed=0, n_random=2000, n_modules=60):
    """random: theorems sampled uniformly; novel: every theorem of n_modules whole source files."""
    rng = np.random.default_rng(seed)
    mods = thm.file_module.dropna().unique()
    c = thm.file_module.value_counts()
    mods = np.array(sorted(m for m in mods if c[m] >= 15))
    held_mods = set(rng.choice(mods, n_modules, replace=False))
    novel = thm.file_module.isin(held_mods).values
    rest = np.where(~novel)[0]
    rnd = rng.choice(rest, n_random, replace=False)
    split = np.array(['train'] * len(thm), dtype=object)
    split[novel] = 'novel'
    split[rnd] = 'random'
    # small validation set from train
    tr = np.where(split == 'train')[0]
    split[rng.choice(tr, 1000, replace=False)] = 'val'
    # theorems kept away from the retriever so the energy stage sees honest (unseen) candidate lists
    tr = np.where(split == 'train')[0]
    split[rng.choice(tr, 16000, replace=False)] = 'stage2'
    return split, held_mods


def excluded_pool_ids(thm, split, pool, held_mods):
    """Premise ids not available at test time: the test theorems themselves and all premises defined in held-out modules."""
    ex = set(thm.pool_id[np.isin(split, ['val', 'random', 'novel']) & (thm.pool_id >= 0)].tolist())
    ex |= set(pool.pid[pool.file_module.isin(held_mods)].tolist())
    return np.array(sorted(ex), dtype=np.int64)
