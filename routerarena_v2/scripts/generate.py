"""Generate budgeted responses for the R2-Router pool with vLLM offline batch inference (runs inside the vLLM container).

For one model and one split of data/pool.jsonl, answers every query under each budget (concise, 200, 500, unlimited)
and appends one JSON line per (query, budget) to gen/<model>/<budget>.jsonl after each batch. A rerun skips the
(query, budget) pairs already written, so the job is resumable. Weights are read once from a local snapshot dir.
"""
import argparse
import json
import os
import time
from pathlib import Path

from vllm import LLM, SamplingParams

ORANGE = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
MODELS = {  # name -> (snapshot dir under ORANGE, extra LLM kwargs, chat template kwargs)
    "gpt-oss-120b": ("models--openai--gpt-oss-120b", {}, {"reasoning_effort": "low"}),
    "gpt-oss-20b": ("models--openai--gpt-oss-20b", {}, {"reasoning_effort": "low"}),
    "gemma-4-31b": ("models--google--gemma-4-31B-it", {"limit_mm_per_prompt": {"image": 0, "audio": 0}}, {}),
    "gemma-4-26b-a4b": ("models--google--gemma-4-26B-A4B-it", {"limit_mm_per_prompt": {"image": 0, "audio": 0}}, {}),
    "nemotron-3.5-lightning-30b": ("models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                                   {"mamba_ssm_cache_dtype": "float16"}, {"enable_thinking": False}),
    "granite-4.2-30b": ("models--ibm-granite--granite-4.2-30b", {}, {"enable_thinking": False}),
}
BUDGETS = ["concise", "200", "500", "unlimited"]
# Thinking is off wherever the chat template allows it (gemma-4 default off; nemotron/granite default on -> False);
# gpt-oss always reasons, so it runs at its lowest effort. Sampling follows each model's generation_config.json
# (vLLM's default sampling params), plus OpenAI's recommendation for gpt-oss (temperature 1.0, top_p 1.0).
OVERRIDE_SAMPLING = {"gpt-oss-120b": {"temperature": 1.0, "top_p": 1.0}, "gpt-oss-20b": {"temperature": 1.0, "top_p": 1.0}}
MAX_TOKENS = {"concise": 1024, "200": 400, "500": 1000, "unlimited": 4096}  # hard cap = 2x budget; recorded as truncation


def system_prompt(budget):
    if budget == "unlimited":
        return None
    if budget == "concise":
        return "Be concise: give the answer directly with as little explanation as possible."
    return f"You must respond in {budget} tokens or fewer, including any reasoning."


def snapshot(model):
    base = Path(ORANGE) / MODELS[model][0] / "snapshots"
    return str(sorted(base.iterdir())[0])


def load_queries(pool, split, model=None):
    if split == "ra_all":  # RouterArena full: every query under every budget (pre-generation for lookup)
        rows = [json.loads(line) for line in open(Path(pool).parent / "routerarena" / "full_prompts.jsonl")]
        return [{**r, "budget": b} for r in rows for b in BUDGETS]
    if split.startswith("ra_"):  # RouterArena: the routing plan's rows assigned to this model
        plan = Path(pool).parent / "routerarena" / f"plan_{split[3:]}.jsonl"
        return [r for r in (json.loads(line) for line in open(plan)) if r["model"] == model]
    rows = [json.loads(line) for line in open(pool)]
    if split == "pilot":
        rows = [r for r in rows if r.get("pilot")]
    elif split == "full":  # pilot queries first, so the pilot numbers are available early
        rows = sorted(rows, key=lambda r: not r.get("pilot"))
    elif split == "smoke":  # 4 pilot queries from every source, so every answer format is exercised
        per = {}
        rows = [r for r in rows if r.get("pilot") and per.setdefault(r["source"], []).append(1) is None
                and len(per[r["source"]]) <= 4]
    return rows


def done_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in open(path):
        try:
            ids.add(json.loads(line)["id"])
        except (ValueError, KeyError):
            continue  # a partial last line from a killed job is ignored and regenerated
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--split", default="pilot", choices=["smoke", "pilot", "full", "ra_full", "ra_all"])
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--n", type=int, default=1, help="samples per (query, budget); >1 writes to <split>_s<n>")
    args = ap.parse_args()

    root = Path(args.root)
    sub = "ra_full" if args.split == "ra_all" else args.split  # ra_all fills the same answer store as ra_full
    out_dir = root / "gen" / args.model / (sub if args.n == 1 else f"{sub}_s{args.n}")
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = load_queries(root / "data" / "pool.jsonl", args.split, args.model)
    _, llm_kwargs, tmpl_kwargs = MODELS[args.model]
    llm = LLM(model=snapshot(args.model), max_model_len=8192, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=True, **llm_kwargs)
    print(f"loaded {args.model}; {len(queries)} queries; sampling {llm.get_default_sampling_params()}; "
          f"template {tmpl_kwargs}", flush=True)

    if args.split.startswith("ra_"):  # each RouterArena query only under its routed budget
        pairs = [([q for q in queries if q["budget"] == b], b) for b in BUDGETS]
    else:
        groups = ([[q for q in queries if q.get("pilot")], [q for q in queries if not q.get("pilot")]]
                  if args.split == "full" else [queries])  # full: all budgets of the pilot subset first
        pairs = [(g, b) for g in groups for b in BUDGETS]
    for group, budget in pairs:
        path = out_dir / f"{budget}.jsonl"
        have = done_ids(path)
        todo = [q for q in group if q["id"] not in have]
        print(f"[{budget}] {len(have)} done, {len(todo)} to do", flush=True)
        sp = llm.get_default_sampling_params()
        for k, v in OVERRIDE_SAMPLING.get(args.model, {}).items():
            setattr(sp, k, v)
        sp.max_tokens, sp.seed, sp.n = MAX_TOKENS[budget], (0 if args.n == 1 else 1), args.n
        sysmsg = system_prompt(budget)
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            convs = [([{"role": "system", "content": sysmsg}] if sysmsg else []) +
                     [{"role": "user", "content": q["prompt"]}] for q in chunk]
            t0 = time.time()
            outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs=tmpl_kwargs or None)
            with open(path, "a") as f:
                for q, o in zip(chunk, outs):
                    for k, c in enumerate(o.outputs):  # all samples of a request are written together
                        f.write(json.dumps({"id": q["id"], "budget": budget, "s": k, "text": c.text,
                                            "out_tokens": len(c.token_ids), "in_tokens": len(o.prompt_token_ids),
                                            "finish": c.finish_reason}, ensure_ascii=False) + "\n")
            print(f"[{budget}] +{len(chunk)}x{args.n} in {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
