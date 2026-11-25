"""GSM8K loading, deterministic subsetting, and answer parsing.

The same parser is used for every condition (README §5: identical answer parser).
"""
import random
import re

from datasets import load_dataset

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_FINAL = re.compile(r"final answer\s*[:：]?\s*\$?\s*(" + _NUM + ")", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*\$?\s*(" + _NUM + r")\s*\}")
_ANY = re.compile(_NUM)


def load_subset(name, config, split, n_examples, seed, offset=0):
    """Return list of dicts {id, question, gold}. `id` is the row index in `split`.

    Subset = permutation[offset : offset + n] of a seed-shuffled index permutation, so it is
    reproducible and disjoint splits (dev / held-out / vector-construction) are carved from
    the same permutation by moving `offset`.
    """
    ds = load_dataset(name, config, split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[offset:offset + n_examples]:
        row = ds[i]
        gold = row["answer"].split("####")[-1].strip()
        out.append({"id": i, "question": row["question"], "gold": normalize(gold)})
    return out


def normalize(s):
    """Canonical numeric string, or None. '1,234.0' -> '1234'."""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else repr(v)


def extract_answer(text):
    """Prefer an explicit 'Final answer: X' marker, then \\boxed{X}, else last number."""
    m = _FINAL.findall(text)
    if m:
        return normalize(m[-1])
    m = _BOXED.findall(text)
    if m:
        return normalize(m[-1])
    m = _ANY.findall(text)
    return normalize(m[-1]) if m else None


def extract_answer_first(text):
    """Like extract_answer, but read the FIRST 'Final answer' marker instead of the last.

    A model can commit to an answer, then write a post-hoc solution ending in a second,
    corrected marker. extract_answer() would credit the correction; this reads the answer the
    model committed to first. Both are logged so the two scoring rules can be compared.
    """
    m = _FINAL.findall(text)
    if m:
        return normalize(m[0])
    return extract_answer(text)


def count_markers(text):
    """Number of 'Final answer' markers in the output (>1 flags answer-then-revise outputs)."""
    return len(_FINAL.findall(text))


def reasoning_prefix(text):
    """Text before the final-answer marker (the 'intermediate reasoning' part)."""
    m = list(_FINAL.finditer(text))
    return text[: m[-1].start()] if m else text
