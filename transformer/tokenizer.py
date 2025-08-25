from typing import List, Tuple, Dict
import json
import os


class SimpleTokenizer:
    """
    Whitespace tokenizer with start/end/pad/unk tokens.
    Suitable for toy translation tasks.
    """
    def __init__(self, vocab=None, add_special=True):
        # vocab: list of tokens
        self.add_special = add_special
        if vocab:
            self.stoi = {tok: i for i, tok in enumerate(vocab)}
            self.itos = {i: tok for tok, i in self.stoi.items()}
        else:
            self.stoi = {}
            self.itos = {}

        # special tokens
        self.pad = "<pad>"
        self.unk = "<unk>"
        self.sos = "<sos>"
        self.eos = "<eos>"

    def build_vocab(self, sentences: List[str], min_freq: int = 1, max_vocab: int = None):
        freq = {}
        for s in sentences:
            for tok in s.strip().split():
                freq[tok] = freq.get(tok, 0) + 1
        toks = [t for t, c in sorted(freq.items(), key=lambda x: -x[1]) if c >= min_freq]
        if max_vocab:
            toks = toks[:max_vocab]
        vocab = toks
        if self.add_special:
            vocab = [self.pad, self.unk, self.sos, self.eos] + vocab
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        self.itos = {i: tok for tok, i in self.stoi.items()}

    def encode(self, text: str, add_sos: bool = True, add_eos: bool = True) -> List[int]:
        parts = text.strip().split()
        ids = []
        for p in parts:
            ids.append(self.stoi.get(p, self.stoi.get(self.unk)))
        if add_sos:
            ids = [self.stoi[self.sos]] + ids
        if add_eos:
            ids = ids + [self.stoi[self.eos]]
        return ids

    def decode(self, ids: List[int], strip_special: bool = True) -> str:
        toks = [self.itos.get(i, self.unk) for i in ids]
        if strip_special:
            toks = [t for t in toks if t not in {self.pad, self.sos, self.eos}]
        return " ".join(toks)

    def vocab_size(self) -> int:
        return len(self.stoi)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi}, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "SimpleTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = SimpleTokenizer()
        tok.stoi = data["stoi"]
        tok.itos = {int(i): t for t, i in tok.stoi.items()}
        return tok
