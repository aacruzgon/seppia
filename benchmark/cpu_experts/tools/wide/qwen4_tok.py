"""Qwen4 tokenizer rebuilt from the GGUF vocab and merges (byte-level BPE, Seppia's qwen2 split rule)."""
import os, pickle
from tokenizers import Tokenizer, Regex, AddedToken, models, pre_tokenizers, decoders
from gguf_tok import read_meta
GGUF = os.path.expanduser('~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+|\s+(?!\S)|\s+")
def load(cache=os.path.join(os.path.dirname(__file__) or '.', '.qwen4_tok.json')):
    if os.path.exists(cache): return Tokenizer.from_file(cache)
    m = read_meta(GGUF, 'tokenizer.ggml.')
    toks, types, merges = m['tokenizer.ggml.tokens'], m['tokenizer.ggml.token_type'], m['tokenizer.ggml.merges']
    vocab = {t: i for i, t in enumerate(toks)}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(x.split(' ', 1)) for x in merges], ignore_merges=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PAT), 'isolated'),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens([AddedToken(toks[i], special=True, normalized=False) for i, t in enumerate(types) if t in (3, 4)])
    tk.save(cache)
    return tk
