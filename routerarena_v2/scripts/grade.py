"""Rule-based grading of generated answers (our own graders; no LLM judge, no RouterArena code).

Reads data/pool.jsonl and gen/<model>/<split>/<budget>.jsonl, scores each (query, model, budget) in [0, 1], and writes
grades/<split>.parquet with columns: id, category, source, part, model, budget, score, out_tokens, in_tokens, finish.
"""
import argparse
import os
import json
import math
import re
import string
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

BUDGETS = ["concise", "200", "500", "unlimited"]
ANSWER_RE = re.compile(r"answer\s*[:：]\s*(.+)", re.I)
CHRF_METRIC = CHRF()


def final_text(text: str) -> str:
    """Drop a reasoning channel (gpt-oss 'analysis...assistantfinal') and keep the final reply."""
    if "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[1]
    return text


def answer_line(text: str) -> str | None:
    hits = ANSWER_RE.findall(text)
    return hits[-1].strip().strip("*").strip() if hits else None


def norm(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not m:
        return None
    v = m[-1] if s and not re.match(r"^-?\d", s) else m[0]
    try:
        if "/" in v:
            a, b = v.split("/")
            return float(a) / float(b)
        return float(v)
    except (ValueError, ZeroDivisionError):
        return None


def close(a: float, b: float) -> bool:
    """1% relative tolerance: gold answers often carry 3-4 significant figures and models round differently."""
    return math.isclose(a, b, rel_tol=1e-2, abs_tol=1e-6)


def grade_mcq(text, gold, extra):
    line = answer_line(text)
    cand = line if line is not None else text[-200:]
    m = re.search(r"\b([A-P])\b", cand.replace("(", " ").replace(")", " "))
    return float(bool(m) and m.group(1) == gold.strip().upper())


def grade_number(text, gold, extra):
    line = answer_line(text)
    pred = to_float(line) if line is not None else None
    if pred is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        pred = to_float(nums[-1]) if nums else None
    g = to_float(str(gold))
    return float(pred is not None and g is not None and close(pred, g))


def boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None


def norm_tex(s: str) -> str:
    s = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".").lower()


def grade_boxed(text, gold, extra):
    pred = boxed(text) or answer_line(text)
    if pred is None:
        return 0.0
    if norm_tex(pred) == norm_tex(gold):
        return 1.0
    a, b = to_float(pred), to_float(gold)
    return float(a is not None and b is not None and re.fullmatch(r"-?[\d.]+", norm_tex(gold) or "x") is not None
                 and close(a, b))


def token_f1(a: str, b: str) -> float:
    ta, tb = a.split(), b.split()
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not ta or not tb or common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def grade_short(text, gold, extra):
    line = answer_line(text)
    pred = norm(line if line is not None else text.strip().splitlines()[-1] if text.strip() else "")
    golds = {norm(gold)} | {norm(a) for a in extra.get("aliases", [])}
    golds.discard("")
    if not pred:
        return 0.0
    if pred in golds or any(len(g) >= 3 and g in pred for g in golds):
        return 1.0
    return float(max(token_f1(pred, g) for g in golds) >= 0.6) if golds else 0.0


def grade_label(text, gold, extra):
    line = answer_line(text)
    cand = norm(line if line is not None else text[-100:])
    labels = extra.get("labels", [])
    hits = [(cand.find(lab), lab) for lab in labels if re.search(rf"\b{lab}\b", cand)]
    return float(bool(hits) and min(hits)[1] == gold)


def grade_translation(text, gold, extra):
    return CHRF_METRIC.sentence_score(text.strip(), [gold]).score / 100.0


def grade_code(text, gold, extra):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    if not blocks:
        return 0.0
    prog = blocks[-1] + "\n" + extra.get("setup", "") + "\n" + "\n".join(extra.get("tests", [])) + "\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=10)
            return float(r.returncode == 0)
        except subprocess.TimeoutExpired:
            return 0.0


def grade_code_io(text, gold, extra):
    """stdin/stdout problems (LiveCodeBench style): the program must print the expected output for every public test."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    if not blocks:
        return 0.0
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(blocks[-1])
        for t in extra.get("io", []):
            try:
                r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, input=t["input"], capture_output=True,
                                   text=True, timeout=10)
            except subprocess.TimeoutExpired:
                return 0.0
            if r.returncode != 0 or r.stdout.split() != str(t["output"]).split():
                return 0.0
    return 1.0


GRADERS = {"mcq": grade_mcq, "number": grade_number, "boxed": grade_boxed, "short": grade_short,
           "label": grade_label, "translation": grade_translation, "code": grade_code,
           "code_io": grade_code_io}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    args = ap.parse_args()
    root = Path(args.root)
    pool = {}
    for line in open(root / "data" / "pool.jsonl"):
        r = json.loads(line)
        pool[r["id"]] = r
    rows = []
    for mdir in sorted((root / "gen").iterdir()):
        for budget in BUDGETS:
            path = mdir / args.split / f"{budget}.jsonl"
            if not path.exists():
                continue
            seen = set()
            for line in open(path):
                try:
                    g = json.loads(line)
                except ValueError:
                    continue
                q = pool.get(g["id"])
                key = (g["id"], g.get("s", 0))
                if q is None or key in seen:
                    continue
                seen.add(key)
                text = final_text(g["text"])
                score = GRADERS[q["answer_type"]](text, q["answer"], q.get("extra", {}))
                rows.append({"id": q["id"], "category": q["category"], "source": q["source"], "part": q["part"],
                             "model": mdir.name, "budget": budget, "s": g.get("s", 0), "score": score, "out_tokens": g["out_tokens"],
                             "in_tokens": g["in_tokens"], "finish": g["finish"]})
    out = root / "grades"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / f"{args.split}.parquet", index=False)
    print(df.groupby(["model", "budget"]).agg(n=("score", "size"), acc=("score", "mean"),
                                              tok=("out_tokens", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
