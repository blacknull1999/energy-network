"""Train a byte-level BPE tokenizer (8192 tokens) on Lean statements and proofs."""
import json, random, sys
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
sys.path.insert(0, '.')
from common import clean_proof
from synth import bloat
SPECIAL = ['<pad>', '<bos>', '<eos>', '<sep>', '<unk>']
def texts():
    rng = random.Random(1)
    for l in open('data/raw.jsonl'):
        r = json.loads(l)
        p = clean_proof(r['proof'])
        yield r['statement']
        yield p
        b = bloat(r['statement'], p, rng)
        if b: yield b
tk = Tokenizer(models.BPE(unk_token='<unk>'))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=8192, special_tokens=SPECIAL, min_frequency=2,
                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tk.train_from_iterator(texts(), trainer=tr)
tk.save('data/tokenizer.json')
print('vocab', tk.get_vocab_size())
