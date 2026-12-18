"""Assemble the RouterArena submission files from the routing plans and our generated answers.

Writes to ra_pred/:
  r2-router.json              8,400 rows: global index, prompt, prediction (model), generated_result, _r2_budget
  r2-router-robustness.json   420 rows: global index, prompt, prediction (no generated_result needed)
  config/r2-router.json       router config (models, description)
  model_profiles_additions.yaml  price-table entries for self-hosted models not yet listed (local size-curve rule)
Nothing is submitted; the user reviews these files.
"""
import argparse
import os
import json
from collections import Counter
from pathlib import Path

from grade import final_text

RA_NAME = {  # our model key -> RouterArena model id
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gpt-oss-20b": "gpt-oss-20b",
    "gemma-4-31b": "google/gemma-4-31b-it",
    "gemma-4-26b-a4b": "google/gemma-4-26b-a4b-it",
    "nemotron-3.5-lightning-30b": "nvidia/nemotron-3.5-lightning",
    "granite-4.2-30b": "ibm-granite/granite-4.2-30b",
}
NEW_PROFILES = {  # self-hosted, not on the price table: priced by active parameters (bf16 weights)
    "ibm-granite/granite-4.2-30b": 30,
}


def load_answers(root: Path, model: str):
    out = {}
    d = root / "gen" / model / "ra_full"
    for f in d.glob("*.jsonl") if d.exists() else []:
        for line in open(f):
            try:
                g = json.loads(line)
            except ValueError:
                continue
            out[(g["id"], g["budget"])] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--out", default="ra_pred", help="output dir under root")
    ap.add_argument("--name", default="r2-router", help="router name (file names and config)")
    ap.add_argument("--description", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / args.out
    (out / "config").mkdir(parents=True, exist_ok=True)
    plan = [json.loads(l) for l in open(root / "data" / "routerarena" / "plan_full.jsonl")]
    answers = {m: load_answers(root, m) for m in {p["model"] for p in plan}}
    rows, missing = [], 0
    for p in plan:
        g = answers[p["model"]].get((p["id"], p["budget"]))
        if g is None:
            missing += 1
            continue
        rows.append({"global index": p["id"], "prompt": p["prompt"], "prediction": RA_NAME[p["model"]],
                     "generated_result": {"generated_answer": final_text(g["text"]).strip(), "success": True,
                                          "token_usage": {"input_tokens": g["in_tokens"],
                                                          "output_tokens": g["out_tokens"],
                                                          "total_tokens": g["in_tokens"] + g["out_tokens"]},
                                          "provider": "local-vllm", "error": None},
                     "_r2_budget": p["budget"]})
    (out / f"{args.name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    rob = [json.loads(l) for l in open(root / "data" / "routerarena" / "plan_robustness.jsonl")]
    (out / f"{args.name}-robustness.json").write_text(json.dumps(
        [{"global index": r["id"], "prompt": r["prompt"], "prediction": RA_NAME[r["model"]]} for r in rob],
        ensure_ascii=False, indent=1))
    used = sorted({RA_NAME[p["model"]] for p in plan} | {RA_NAME[r["model"]] for r in rob})
    cfg = {"pipeline_params": {"router_name": args.name, "router_cls_name": "R2Router", "models": used,
                               "description": ("R2-Router (resubmission): routes over (model, output-length budget) "
                                               "with quality predicted from query embeddings (EmbeddingGemma-300m), "
                                               "trained only on public non-RouterArena datasets; open-weight models "
                                               "served locally with vLLM. Budgets: concise, 200, 500, unlimited.")}}
    if args.description:
        cfg["pipeline_params"]["description"] = args.description
    (out / "config" / f"{args.name}.json").write_text(json.dumps(cfg, indent=1))
    yaml = [f'  "{k}":\n    local: {{active_params_b: {v}, bits: 16}}\n    source: "local-model rule '
            f'(model_cost/local_pricing.yaml)"\n    note: "self-hosted with vLLM (bf16), not listed on OpenRouter"\n'
            f'    sync: false' for k, v in NEW_PROFILES.items() if k in used]
    (out / "model_profiles_additions.yaml").write_text("\n".join(yaml) + "\n")
    print(f"full rows {len(rows)} (missing {missing}); robustness rows {len(rob)}")
    print(Counter((r["prediction"], r["_r2_budget"]) for r in rows).most_common())


if __name__ == "__main__":
    main()
