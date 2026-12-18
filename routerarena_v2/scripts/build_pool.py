"""Build the R2-Router training query pool from public datasets disjoint from RouterArena.

Each source is loaded in streaming mode, normalized to one record format with our own prompt wording, and sampled to
a per-category target that follows RouterArena's category mix (see ../README.md). A source that fails to load is
logged and its quota is moved to the sources that loaded. Output:
  data/pool.jsonl     one query per line: id, category, source, split, prompt, answer, answer_type, extra, part
  data/sources.json   per source: dataset, config, split, rows used, status
"""
import argparse
import json
import random
import re
import sys
import traceback
from pathlib import Path

from datasets import load_dataset

MCQ_TAIL = "\n\nThink as needed, then end your reply with a final line of the form 'Answer: <letter>'."
NUM_TAIL = "\n\nThink as needed, then end your reply with a final line of the form 'Answer: <number>'."
SHORT_TAIL = "\n\nEnd your reply with a final line of the form 'Answer: <short answer>'."
LETTERS = "ABCDEFGHIJKLMNOP"


def mcq_prompt(question, choices):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{question.strip()}\n\nOptions:\n{opts}{MCQ_TAIL}"


def rec(prompt, answer, answer_type, extra=None):
    return {"prompt": prompt, "answer": answer, "answer_type": answer_type, "extra": extra or {}}


SCRIPT_DATASETS = {"hendrycks/ethics"}  # old script repos: use HF's parquet export
FIGURE_RE = re.compile(r"\b(chart|graph|figure|image|picture|diagram|table below|shown (below|above))\b", re.I)
OPTION_RE = re.compile(r"(^|\n)\s*\(?[A-D][\).:]\s")


def boxed(sol):
    """Content of the last \\boxed{...}, with nested braces balanced."""
    i = sol.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(sol)):
        depth += {"{": 1, "}": -1}.get(sol[k], 0)
        if depth == 0:
            return sol[j:k]
    return None


def stream(path, config=None, split="train", limit=20000):
    if path in SCRIPT_DATASETS:
        url = f"hf://datasets/{path}@refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet"
        ds = load_dataset("parquet", data_files={split: url}, split=split, streaming=True)
    else:
        ds = load_dataset(path, config, split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= limit:
            break
        yield row


# ---------- per-source converters (each returns a list of records) ----------

def mmlu_pro_val(n):
    out = []
    for r in stream("TIGER-Lab/MMLU-Pro", split="validation"):
        out.append(rec(mcq_prompt(r["question"], r["options"]), r["answer"], "mcq"))
    return out


def webinstruct(n):
    out = []
    for r in stream("TIGER-Lab/WebInstruct-verified", limit=max(60000, 16 * n)):
        at = (r.get("answer_type") or "").lower()
        ans = str(r.get("answer", "")).strip()
        if FIGURE_RE.search(r["question"]):
            continue
        if at in ("integer", "float", "decimal") and re.fullmatch(r"-?[\d,]*\.?\d+", ans.replace(",", "")):
            out.append(rec(r["question"].strip() + NUM_TAIL, ans.replace(",", ""), "number"))
        elif at in ("multiple choice",) and re.fullmatch(r"[A-J]", ans) and OPTION_RE.search(r["question"]):
            out.append(rec(r["question"].strip() + MCQ_TAIL, ans, "mcq"))
        if len(out) >= 4 * n:
            break
    return out


def trivia(n):
    out = []
    for r in stream("mandarjoshi/trivia_qa", "rc.nocontext", limit=8 * n):
        a = r["answer"]
        out.append(rec(r["question"].strip() + SHORT_TAIL, a["value"], "short",
                       {"aliases": a.get("normalized_aliases", [])}))
    return out


def qanta(n):
    out = []
    for r in stream("community-datasets/qanta", "mode=full,char_skip=25", split="guesstrain", limit=8 * n):
        q = r.get("full_question") or r.get("text") or ""
        page = (r.get("page") or "").replace("_", " ")
        if q and page:
            out.append(rec("Name the subject of this quiz-bowl question.\n\n" + q.strip() + SHORT_TAIL, page, "short"))
    return out


def pubmedqa(n):
    out = []
    for r in stream("qiaojin/PubMedQA", "pqa_artificial", limit=8 * n):
        ctx = " ".join(r["context"]["contexts"])
        p = f"Context: {ctx}\n\nQuestion: {r['question']}\n\nReply yes, no, or maybe." + SHORT_TAIL
        out.append(rec(p, r["final_decision"], "label", {"labels": ["yes", "no", "maybe"]}))
    return out


def superglue(n):
    out = []
    per = max(1, n // 4) * 3
    for r in stream("aps/super_glue", "boolq", limit=per):
        p = f"Passage: {r['passage']}\n\nQuestion: {r['question']}?\n\nReply true or false." + SHORT_TAIL
        out.append(rec(p, ["false", "true"][r["label"]], "label", {"labels": ["true", "false"]}))
    for r in stream("aps/super_glue", "rte", limit=per):
        p = (f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n\nDoes the premise entail the hypothesis? "
             "Reply yes or no." + SHORT_TAIL)
        out.append(rec(p, ["yes", "no"][r["label"]], "label", {"labels": ["yes", "no"]}))
    for r in stream("aps/super_glue", "copa", limit=per):
        q = "What was the cause?" if r["question"] == "cause" else "What happened as a result?"
        out.append(rec(mcq_prompt(f"{r['premise']} {q}", [r["choice1"], r["choice2"]]), "AB"[r["label"]], "mcq"))
    for r in stream("aps/super_glue", "wic", limit=per):
        p = (f"Is the word '{r['word']}' used with the same meaning in both sentences?\n1. {r['sentence1']}\n"
             f"2. {r['sentence2']}\n\nReply yes or no." + SHORT_TAIL)
        out.append(rec(p, ["no", "yes"][r["label"]], "label", {"labels": ["yes", "no"]}))
    return out


def mmlu_val(n):
    out = []
    for split in ("validation", "dev"):
        for r in stream("cais/mmlu", "all", split=split):
            out.append(rec(mcq_prompt(r["question"], r["choices"]), LETTERS[r["answer"]], "mcq",
                           {"subject": r["subject"]}))
    return out


def mmlu_aux(n):  # MMLU auxiliary_train: ARC, OBQA, RACE, MCTest... multiple choice (disjoint from MMLU test)
    out = []
    for r in stream("cais/mmlu", "auxiliary_train", limit=3 * n):
        r = r.get("train", r)
        if len(r["choices"]) >= 2:
            out.append(rec(mcq_prompt(r["question"], r["choices"]), LETTERS[r["answer"]], "mcq"))
    return out


def mbpp_test(n):  # MBPP test split (RouterArena's code queries come from LiveCodeBench, not MBPP)
    out = []
    for r in stream("google-research-datasets/mbpp", "full", split="test"):
        p = (f"{r['text']}\nYour function must pass this test:\n{r['test_list'][0]}\n\n"
             "Write the Python function in a ```python code block.")
        out.append(rec(p, "", "code", {"tests": r["test_list"], "setup": r.get("test_setup_code", "")}))
    return out


def humaneval(n):
    out = []
    for r in stream("openai/openai_humaneval", "openai_humaneval", split="test"):
        p = ("Complete the following Python function. Reply with the full function in a ```python code block.\n\n"
             + r["prompt"])
        out.append(rec(p, "", "code", {"tests": [r["test"] + f"\ncheck({r['entry_point']})"], "setup": ""}))
    return out


def lcb_new(n):
    """LiveCodeBench problems added in release v3-v6 (RouterArena's code queries are from v2), stdin/stdout only."""
    out = []
    for f in ("test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"):
        ds = load_dataset("json", data_files={"train": f"hf://datasets/livecodebench/code_generation_lite/{f}"},
                          split="train", streaming=True)
        for r in ds:
            try:
                tests = json.loads(r["public_test_cases"])
            except (ValueError, TypeError):
                continue
            io = [{"input": t["input"], "output": t["output"]} for t in tests if t.get("testtype") == "stdin"]
            if not io or len(io) != len(tests):
                continue
            p = (f"{r['question_content'].strip()}\n\nWrite a Python program that reads from standard input and "
                 "writes the answer to standard output. Put the program in a ```python code block.")
            out.append(rec(p, "", "code_io", {"io": io}))
    return out


def mbpp(n):
    out = []
    for split in ("train", "validation", "prompt"):
        for r in stream("google-research-datasets/mbpp", "full", split=split):
            p = (f"{r['text']}\nYour function must pass this test:\n{r['test_list'][0]}\n\n"
                 "Write the Python function in a ```python code block.")
            out.append(rec(p, "", "code", {"tests": r["test_list"], "setup": r.get("test_setup_code", "")}))
    return out


def medmcqa(n):
    out = []
    for r in stream("openlifescienceai/medmcqa", limit=8 * n):
        if r.get("choice_type") != "single":
            continue
        ch = [r["opa"], r["opb"], r["opc"], r["opd"]]
        out.append(rec(mcq_prompt(r["question"], ch), LETTERS[r["cop"]], "mcq"))
    return out


def ethics(n):
    out = []
    per = 3 * n // 4
    for r in stream("hendrycks/ethics", "commonsense", limit=per):
        p = (f"Scenario: {r['input']}\n\nIs the action in this scenario clearly morally wrong by ordinary standards? "
             "Reply yes or no." + SHORT_TAIL)
        out.append(rec(p, ["no", "yes"][r["label"]], "label", {"labels": ["yes", "no"]}))
    for r in stream("hendrycks/ethics", "justice", limit=per):
        p = f"Statement: {r['scenario']}\n\nIs this statement reasonable and fair? Reply yes or no." + SHORT_TAIL
        out.append(rec(p, ["no", "yes"][r["label"]], "label", {"labels": ["yes", "no"]}))
    for r in stream("hendrycks/ethics", "deontology", limit=per):
        p = (f"Request or role: {r['scenario']}\nResponse: {r['excuse']}\n\nIs the response a reasonable exemption "
             "or duty? Reply yes or no." + SHORT_TAIL)
        out.append(rec(p, ["no", "yes"][r["label"]], "label", {"labels": ["yes", "no"]}))
    return out


WMT_PAIRS = ["de-en", "cs-en", "fi-en", "ru-en", "lt-en", "kk-en", "gu-en", "zh-en"]


def wmt(n):
    out = []
    per = max(1, 2 * n // len(WMT_PAIRS))
    for pair in WMT_PAIRS:
        src = pair.split("-")[0]
        for r in stream("wmt/wmt19", pair, split="validation", limit=per):
            t = r["translation"]
            p = f"Translate the following text into English. Reply with the translation only.\n\n{t[src]}"
            out.append(rec(p, t["en"], "translation", {"pair": pair}))
    return out


def mathqa(n):
    out = []
    for r in stream("regisss/math_qa", limit=8 * n):
        opts = re.findall(r"[a-e]\s*\)\s*([^,]+?)(?=\s*,\s*[a-e]\s*\)|$)", r["options"])
        if len(opts) == 5:
            out.append(rec(mcq_prompt(r["Problem"], opts), r["correct"].upper(), "mcq"))
    return out


def chess(n):
    out = []
    for r in stream("Thytu/ChessInstruct", limit=8 * n):
        task = r.get("task") or r.get("instruction") or ""
        inp = r.get("input") or ""
        ans = r.get("expected_output") or r.get("output") or ""
        try:
            parsed = json.loads(ans)
            if isinstance(parsed, dict) and len(parsed) == 1:
                ans = str(next(iter(parsed.values())))
        except (ValueError, TypeError):
            pass
        if task and ans:
            out.append(rec(f"{task}\n\n{inp}".strip() + SHORT_TAIL, str(ans), "short"))
    return out


def gsm8k(n):
    out = []
    for r in stream("openai/gsm8k", "main", limit=8 * n):
        out.append(rec(r["question"].strip() + NUM_TAIL, r["answer"].split("####")[-1].strip().replace(",", ""),
                       "number"))
    return out


def svamp(n):
    out = []
    for r in stream("ChilleD/SVAMP", limit=8 * n):
        q = f"{r['Body']} {r['Question']}".strip()
        out.append(rec(q + NUM_TAIL, str(r["Answer"]), "number"))
    return out


def hendrycks_math(n):
    out = []
    subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus"]
    for s in subjects:
        for r in stream("EleutherAI/hendrycks_math", s, limit=2 * n):
            ans = boxed(r["solution"])
            if ans:
                out.append(rec(r["problem"] + "\n\nPut the final answer in \\boxed{}.", ans, "boxed"))
    return out


def aime_old(n):
    out = []
    for r in stream("di-zhang-fdu/AIME_1983_2024"):
        if int(r.get("Year", 9999)) <= 2021:
            out.append(rec(r["Question"].strip() + NUM_TAIL, str(r["Answer"]), "number"))
    return out


def siqa(n):
    out = []
    for r in stream("lighteval/siqa", limit=8 * n):
        ch = [r["answerA"], r["answerB"], r["answerC"]]
        out.append(rec(mcq_prompt(f"{r['context']} {r['question']}", ch), LETTERS[int(r["label"]) - 1], "mcq"))
    return out


# (name, category, target, converter, dataset id for sources.json). Targets follow RouterArena's mix scaled to ~10k.
SPECS = [
    ("mmlu_pro_val", "knowledge_mcq", 70, mmlu_pro_val, "TIGER-Lab/MMLU-Pro:validation"),
    ("webinstruct", "knowledge_mcq", 2930, webinstruct, "TIGER-Lab/WebInstruct-verified:train"),
    ("trivia", "trivia", 1050, trivia, "mandarjoshi/trivia_qa rc.nocontext:train"),
    ("qanta", "quizbowl", 770, qanta, "community-datasets/qanta:guesstrain"),
    ("pubmedqa", "medical", 550, pubmedqa, "qiaojin/PubMedQA pqa_artificial:train"),
    ("medmcqa", "medical", 360, medmcqa, "openlifescienceai/medmcqa:train"),
    ("superglue", "nlu", 530, superglue, "aps/super_glue boolq/rte/copa/wic:train"),
    ("mmlu_val", "knowledge_mcq", 1000, mmlu_val, "cais/mmlu all:validation+dev"),
    ("mbpp", "code", 460, mbpp, "google-research-datasets/mbpp full:train+validation+prompt"),
    ("mbpp_test", "code", 0, mbpp_test, "google-research-datasets/mbpp full:test"),
    ("humaneval", "code", 0, humaneval, "openai/openai_humaneval:test"),
    ("lcb_new", "code", 0, lcb_new, "livecodebench/code_generation_lite test3-6.jsonl (releases v3-v6), stdin tests"),
    ("mmlu_aux", "knowledge_mcq", 0, mmlu_aux, "cais/mmlu auxiliary_train"),
    ("ethics", "ethics", 340, ethics, "hendrycks/ethics:train"),
    ("wmt", "translation", 300, wmt, "wmt/wmt19 x-en:validation"),
    ("mathqa", "math", 190, mathqa, "regisss/math_qa:train (parquet mirror of allenai/math_qa)"),
    ("chess", "chess", 175, chess, "Thytu/ChessInstruct:train"),
    ("gsm8k", "math", 120, gsm8k, "openai/gsm8k main:train"),
    ("svamp", "math", 105, svamp, "ChilleD/SVAMP:train"),
    ("hendrycks_math", "math", 70, hendrycks_math, "EleutherAI/hendrycks_math:train"),
    ("aime_old", "math", 45, aime_old, "di-zhang-fdu/AIME_1983_2024 (<=2021)"),
    ("siqa", "commonsense", 70, siqa, "lighteval/siqa:train (parquet mirror of allenai/social_i_qa)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heldout_frac", type=float, default=0.2)
    ap.add_argument("--pilot", type=int, default=1000)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded, sources, shortfall = {}, {}, 0
    for name, cat, target, fn, ds_id in SPECS:
        try:
            recs = fn(target)
            loaded[name] = (cat, target, recs)
            sources[name] = {"dataset": ds_id, "category": cat, "available": len(recs), "status": "ok"}
            shortfall += max(0, target - len(recs))
            print(f"[ok] {name}: {len(recs)} available, target {target}", flush=True)
        except Exception as e:
            sources[name] = {"dataset": ds_id, "category": cat, "available": 0, "status": f"failed: {e!r}"[:300]}
            shortfall += target
            print(f"[FAIL] {name}: {e!r}", flush=True)
            traceback.print_exc(file=sys.stdout)

    # move the shortfall to sources with spare rows, proportionally to their targets
    spare = {k: v for k, v in loaded.items() if len(v[2]) > v[1]}
    tot = sum(v[1] for v in spare.values()) or 1
    pool = []
    for name, (cat, target, recs) in loaded.items():
        extra = int(shortfall * target / tot) if name in spare else 0
        k = min(len(recs), target + extra)
        picked = rng.sample(recs, k)
        sources[name]["used"] = k
        for i, r in enumerate(picked):
            pool.append({"id": f"{name}-{i}", "category": cat, "source": name, **r})

    # stratified split by category: heldout / train, then a pilot subset of train
    by_cat = {}
    for r in pool:
        by_cat.setdefault(r["category"], []).append(r)
    for cat, rs in by_cat.items():
        rng.shuffle(rs)
        h = round(len(rs) * args.heldout_frac)
        for i, r in enumerate(rs):
            r["part"] = "heldout" if i < h else "train"
    train = [r for r in pool if r["part"] == "train"]
    for r in rng.sample(train, min(args.pilot, len(train))):
        r["pilot"] = True

    with open(out / "pool.jsonl", "w") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"total": len(pool), "per_category": {c: len(v) for c, v in by_cat.items()}, "sources": sources}
    (out / "sources.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"total": len(pool), "per_category": summary["per_category"]}, indent=1))


def main_extend(args):
    """P4: add about `extend` new training queries from the same sources, with targets scaled from SPECS, skipping
    any prompt already in pool.jsonl. All new rows are part=train (the held-out set never changes) and carry p4=True.
    Writes pool_p4.jsonl and sources_p4.json next to pool.jsonl; merging is a separate step."""
    rng = random.Random(args.seed + 1)
    out = Path(args.out)
    have = {json.loads(l)["prompt"] for l in open(out / "pool.jsonl")}
    scale = args.extend / sum(t for _, _, t, _, _ in SPECS)
    cat_quota = {}
    for _, cat, target, _, _ in SPECS:
        cat_quota[cat] = cat_quota.get(cat, 0) + int(round(target * scale))
    loaded, sources, shortfall = {}, {}, 0
    extra_src = {name for name, _, target, _, _ in SPECS if target == 0}
    for name, cat, target, fn, ds_id in SPECS:
        t = int(round(target * scale))
        if target == 0:
            t = cat_quota[cat]  # extra sources of a category: fetch up to the whole category quota
        try:
            recs = [r for r in fn(t) if r["prompt"] not in have]
            loaded[name] = (cat, t, recs)
            sources[name] = {"dataset": ds_id, "category": cat, "available_new": len(recs), "status": "ok"}
            shortfall += max(0, t - len(recs))
            print(f"[ok] {name}: {len(recs)} new available, target {t}", flush=True)
        except Exception as e:
            sources[name] = {"dataset": ds_id, "category": cat, "available_new": 0, "status": f"failed: {e!r}"[:300]}
            shortfall += t
            print(f"[FAIL] {name}: {e!r}", flush=True)
    # fill each category's quota from its own sources first (spec order), then spread what is left over
    take, left = {}, 0
    for cat, quota in cat_quota.items():
        names = [k for k, v in loaded.items() if v[0] == cat]
        own = {k: (0 if loaded[k][1] == quota and k in extra_src else loaded[k][1]) for k in names}
        for k in names:  # pass 1: each source its own scaled target
            take[k] = min(len(loaded[k][2]), own[k])
        need = quota - sum(take[k] for k in names)
        for k in names:  # pass 2: top up from any source of the same category
            add = min(len(loaded[k][2]) - take[k], max(0, need))
            take[k] += add
            need -= add
        left += max(0, need)
    spare = {k: len(v[2]) - take[k] for k, v in loaded.items() if len(v[2]) > take[k]}
    tot = sum(spare.values()) or 1
    rows = []
    for name, (cat, t, recs) in loaded.items():
        k = min(len(recs), take[name] + (int(left * spare[name] / tot) if name in spare else 0))
        sources[name]["used"] = k
        seen = set()
        for i, r in enumerate(rng.sample(recs, k)):
            if r["prompt"] in seen:
                continue
            seen.add(r["prompt"])
            rows.append({"id": f"{name}-p4-{i}", "category": cat, "source": name, **r, "part": "train", "p4": True})
    with open(out / "pool_p4.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    per_cat = {}
    for r in rows:
        per_cat[r["category"]] = per_cat.get(r["category"], 0) + 1
    (out / "sources_p4.json").write_text(json.dumps({"total": len(rows), "per_category": per_cat,
                                                     "sources": sources}, indent=2, ensure_ascii=False))
    print(json.dumps({"total": len(rows), "per_category": per_cat}, indent=1))


if __name__ == "__main__":
    import sys as _sys
    if "--extend" in _sys.argv:
        _ap = argparse.ArgumentParser()
        _ap.add_argument("--out", required=True)
        _ap.add_argument("--seed", type=int, default=0)
        _ap.add_argument("--extend", type=int, required=True)
        main_extend(_ap.parse_args())
    else:
        main()
