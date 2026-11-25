"""Dataset-specific pieces behind one interface, selected by the config's data.name.

A task provides:
  question_key            field holding the problem text in the HF dataset
  load_subset(...)        seeded permutation slice -> list of {id, question, gold, ...}
  extract_last(text)      prediction from the LAST 'Final answer' marker (fallbacks per task)
  extract_first(text)     prediction from the FIRST 'Final answer' marker
  count_markers(text)     number of 'Final answer' markers
  is_correct(pred, gold)  answer equivalence
  reasoning_prefix(text)  text before the last marker
"""
import random
import re

from datasets import load_dataset

from cot_vector import gsm8k

_MARK = re.compile(r"final answer\s*[:：]?", re.IGNORECASE)


class GSM8K:
    question_key = "question"
    load_subset = staticmethod(gsm8k.load_subset)
    extract_last = staticmethod(gsm8k.extract_answer)
    extract_first = staticmethod(gsm8k.extract_answer_first)
    count_markers = staticmethod(gsm8k.count_markers)
    reasoning_prefix = staticmethod(gsm8k.reasoning_prefix)

    @staticmethod
    def is_correct(pred, gold):
        return pred is not None and pred == gold


def _boxed(s):
    """Contents of every \\boxed{...} in s, with balanced braces."""
    out, i = [], 0
    while True:
        k = s.find("\\boxed", i)
        if k < 0:
            return out
        j = s.find("{", k)
        if j < 0:
            return out
        depth, m = 0, j
        while m < len(s):
            if s[m] == "{":
                depth += 1
            elif s[m] == "}":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        out.append(s[j + 1:m].strip())
        i = m + 1


def _after_marker(text, which):
    ms = list(_MARK.finditer(text))
    if not ms:
        return None
    m = ms[0] if which == "first" else ms[-1]
    # Prefer a \boxed{} following the marker (before the next marker), so "The final answer is:\n
    # \[ \boxed{x} \]" reads x rather than "is:". Otherwise take the rest of the marker's line.
    nxt = [k.start() for k in ms if k.start() > m.start()]
    seg = text[m.end(): nxt[0] if nxt else len(text)]
    b = _boxed(seg)
    if b:
        return b[0]
    line = seg.strip().split("\n")[0].strip()
    line = re.sub(r"^(is|was)\b\s*[:：]?", "", line, flags=re.IGNORECASE).strip().strip("$").strip()
    return line.rstrip(".").strip() or None


class MATH500:
    question_key = "problem"

    @staticmethod
    def load_subset(name, config, split, n_examples, seed, offset=0):
        ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        return [{"id": i, "question": ds[i]["problem"], "gold": ds[i]["answer"], "level": ds[i]["level"],
                 "subject": ds[i]["subject"]} for i in idx[offset:offset + n_examples]]

    @staticmethod
    def extract_last(text):
        a = _after_marker(text, "last")
        if a is None:
            b = _boxed(text)
            a = b[-1] if b else None
        return a

    @staticmethod
    def extract_first(text):
        a = _after_marker(text, "first")
        if a is None:
            b = _boxed(text)
            a = b[0] if b else None
        return a

    @staticmethod
    def count_markers(text):
        return len(_MARK.findall(text))

    @staticmethod
    def reasoning_prefix(text):
        ms = list(_MARK.finditer(text))
        return text[: ms[-1].start()] if ms else text

    @staticmethod
    def is_correct(pred, gold):
        if pred is None:
            return False
        from math_verify import parse, verify
        try:
            return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
        except Exception:
            return pred.replace(" ", "") == gold.replace(" ", "")


class AIME(MATH500):
    """AIME 2024 + 2025 (60 problems, integer answers 0-999). Parsing is MATH500's (\\boxed after the
    marker); scoring compares integers, falling back to math_verify for non-integer predictions."""
    SOURCES = [("HuggingFaceH4/aime_2024", "train", "2024"), ("MathArena/aime_2025", "train", "2025")]

    @staticmethod
    def load_subset(name, config, split, n_examples, seed, offset=0):
        rows = []
        for src, sp, year in AIME.SOURCES:
            for r in load_dataset(src, split=sp):
                rows.append({"question": r["problem"], "gold": str(r["answer"]).strip(), "year": year})
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        return [{"id": i, **rows[i]} for i in idx[offset:offset + n_examples]]

    @staticmethod
    def is_correct(pred, gold):
        if pred is None:
            return False
        s = re.sub(r"\\text\{([^}]*)\}", r"\1", pred)
        s = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
        if s.isdigit():
            return int(s) == int(gold)
        return MATH500.is_correct(pred, gold)


def _literal(s):
    import ast
    try:
        return True, ast.literal_eval(s)
    except Exception:
        return False, None


class CRUXEval:
    """CRUXEval-O: predict f(input) for a short Python function. The answer is a Python literal,
    scored by literal equality; no generated code is executed."""
    question_key = "question"

    @staticmethod
    def load_subset(name, config, split, n_examples, seed, offset=0):
        ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        return [{"id": i, "gold": ds[i]["output"],
                 "question": f"```python\n{ds[i]['code']}\n```\n\nWhat is the output of f({ds[i]['input']})?"}
                for i in idx[offset:offset + n_examples]]

    @staticmethod
    def _clean(a):
        a = a.strip().strip("`").strip()
        if a.startswith("python\n"):
            a = a[len("python\n"):].strip()
        if "==" in a and a.lstrip().startswith(("f(", "assert")):
            a = a.split("==", 1)[1].strip()
        return a.rstrip(".").strip() if not _literal(a)[0] else a

    @staticmethod
    def _after_marker(text, which):
        ms = list(_MARK.finditer(text))
        if not ms:
            return None
        m = ms[0] if which == "first" else ms[-1]
        nxt = [k.start() for k in ms if k.start() > m.start()]
        seg = text[m.end(): nxt[0] if nxt else len(text)].replace("```python", "").replace("```", "")
        lines = [l.strip() for l in seg.split("\n") if l.strip()]
        return CRUXEval._clean(lines[0]) if lines else None

    @staticmethod
    def _fallback(text):
        spans = re.findall(r"`([^`\n]+)`", text)
        return CRUXEval._clean(spans[-1]) if spans else None

    @staticmethod
    def extract_last(text):
        a = CRUXEval._after_marker(text, "last")
        return a if a is not None else CRUXEval._fallback(text)

    @staticmethod
    def extract_first(text):
        a = CRUXEval._after_marker(text, "first")
        return a if a is not None else CRUXEval._fallback(text)

    count_markers = staticmethod(MATH500.count_markers)
    reasoning_prefix = staticmethod(MATH500.reasoning_prefix)

    @staticmethod
    def is_correct(pred, gold):
        if pred is None:
            return False
        ok_p, p = _literal(pred)
        ok_g, g = _literal(gold)
        if ok_p and ok_g:
            return type(p) == type(g) and p == g
        # unquoted string answer (abc for 'abc'): compare against the gold string's value
        if not ok_p and ok_g and isinstance(g, str):
            return pred.strip() == g
        return pred.strip() == gold.strip()


class _ShortAnswer:
    """Shared parsing for tasks whose answer is one token-like label (a letter, Yes/No)."""
    LABEL = None      # regex with one group capturing the label
    FLAGS = 0
    count_markers = staticmethod(MATH500.count_markers)
    reasoning_prefix = staticmethod(MATH500.reasoning_prefix)

    @classmethod
    def _norm(cls, s):
        return s

    @classmethod
    def _find(cls, seg, last=False):
        hits = re.findall(cls.LABEL, seg, flags=cls.FLAGS)
        return cls._norm((hits[-1] if last else hits[0]).upper()) if hits else None

    @classmethod
    def _extract(cls, text, which):
        ms = list(_MARK.finditer(text))
        if ms:
            m = ms[0] if which == "first" else ms[-1]
            nxt = [k.start() for k in ms if k.start() > m.start()]
            seg = text[m.end(): nxt[0] if nxt else len(text)].strip()
            return cls._find(seg.split("\n")[0]) if seg else None
        lines = [l for l in text.strip().split("\n") if l.strip()]
        return cls._find(lines[-1], last=True) if lines else None

    @classmethod
    def extract_last(cls, text):
        return cls._extract(text, "last")

    @classmethod
    def extract_first(cls, text):
        return cls._extract(text, "first")

    @staticmethod
    def is_correct(pred, gold):
        return pred is not None and pred == gold


class CulturalBench(_ShortAnswer):
    """CulturalBench-Easy: 4-option cultural-knowledge MCQ (45 countries). The released gold letter is
    54% 'A', so options are re-ordered with a per-question seeded permutation to balance positions."""
    question_key = "question"
    LABEL = r"\b([ABCD])\b"

    @staticmethod
    def load_subset(name, config, split, n_examples, seed, offset=0):
        ds = load_dataset(name, config, split=split)
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        out = []
        for i in idx[offset:offset + n_examples]:
            r = ds[i]
            opts = [r[f"prompt_option_{c}"] for c in "abcd"]
            correct = opts["ABCD".index(r["answer"])]
            random.Random(seed * 100003 + i).shuffle(opts)
            body = "\n".join(f"{c}. {o}" for c, o in zip("ABCD", opts))
            out.append({"id": i, "question": f"{r['prompt_question']}\n\n{body}",
                        "gold": "ABCD"[opts.index(correct)], "country": r["country"]})
        return out


class StrategyQA(_ShortAnswer):
    """StrategyQA (test, 687): implicit multi-hop commonsense yes/no questions (non-math reasoning)."""
    question_key = "question"
    LABEL = r"\b(yes|no|true|false)\b"
    FLAGS = re.IGNORECASE

    @classmethod
    def _norm(cls, s):
        return {"TRUE": "YES", "FALSE": "NO"}.get(s, s)

    @staticmethod
    def load_subset(name, config, split, n_examples, seed, offset=0):
        ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        return [{"id": i, "question": ds[i]["question"], "gold": "YES" if ds[i]["answer"] else "NO"}
                for i in idx[offset:offset + n_examples]]


def get_task(data_cfg):
    if "culturalbench" in data_cfg["name"].lower():
        return CulturalBench
    if "strategyqa" in data_cfg["name"].lower():
        return StrategyQA
    if "cruxeval" in data_cfg["name"].lower():
        return CRUXEval
    if "AIME" in data_cfg["name"]:
        return AIME
    return MATH500 if "MATH-500" in data_cfg["name"] else GSM8K
