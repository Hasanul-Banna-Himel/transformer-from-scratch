import random
from typing import List, Tuple


def pig_latin(word: str) -> str:
    """
    Very simple Pig Latin:
    - move first consonant cluster to end + 'ay', vowels add 'way'
    This is simplistic and works for demo.
    """
    vowels = "aeiou"
    w = word.strip().lower()
    if not w:
        return w
    if w[0] in vowels:
        return w + "way"
    # find first vowel
    for i, ch in enumerate(w):
        if ch in vowels:
            return w[i:] + w[:i] + "ay"
    return w + "ay"


def make_piglatin_dataset(sentences: List[str], n=1000, max_len=6) -> List[Tuple[str, str]]:
    """
    From list of English sentences (words separated by spaces),
    produce (src, tgt) pairs where tgt is pig latin translation.
    Samples randomly n examples by choosing up to max_len words from sentences.
    """
    examples = []
    words = " ".join(sentences).split()
    for _ in range(n):
        L = random.randint(1, max_len)
        s = " ".join(random.choices(words, k=L))
        t = " ".join(pig_latin(w) for w in s.split())
        examples.append((s, t))
    return examples


def build_vocab_from_text(sentences: List[str], min_freq: int = 1, max_vocab: int = None):
    from collections import Counter
    cnt = Counter()
    for s in sentences:
        for tok in s.strip().split():
            cnt[tok] += 1
    toks = [t for t, c in cnt.most_common() if c >= min_freq]
    if max_vocab:
        toks = toks[:max_vocab]
    return toks
