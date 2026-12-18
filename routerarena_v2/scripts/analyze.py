"""Summarize a graded split: accuracy, length, budget compliance, cost and an Arena-score estimate per (model, budget),
the best single configuration, and the oracle upper bound. Writes grades/<split>_report.md.

Prices follow RouterArena's rules (model_cost/model_profiles.yaml, local_pricing.yaml as of 2026-11-16): listed models
at their OpenRouter price; self-hosted unlisted models at the size-curve price of their active parameters (>= 8 bits).
The Arena score uses RouterArena's formula with cost in $ per 1,000 queries. Our pool and prompts differ from
RouterArena's, so these numbers are indicative only.
"""
import argparse
import os
import math
from pathlib import Path

import pandas as pd


def size_curve(active_b):
    return {"in": 0.0669 * active_b ** 0.325, "out": 0.2153 * active_b ** 0.316}


PRICES = {  # USD per 1M tokens
    "gpt-oss-120b": {"in": 0.115, "out": 0.51},
    "gpt-oss-20b": {"in": 0.04, "out": 0.15},
    "gemma-4-31b": {"in": 0.145, "out": 0.4},
    "gemma-4-26b-a4b": size_curve(4.0),
    "nemotron-3.5-lightning-30b": size_curve(3.0),
    "granite-4.2-30b": size_curve(30.0),
}
NUMERIC_BUDGET = {"200": 200, "500": 500}


def arena(cost_per_1k, acc, beta=0.1, c_max=200, c_min=0.0044):
    c = (math.log2(c_max) - math.log2(max(cost_per_1k, c_min))) / (math.log2(c_max) - math.log2(c_min))
    return (1 + beta) * acc * c / (beta * acc + c) if acc > 0 else 0.0


def add_cost(df):
    p_in = df.model.map(lambda m: PRICES[m]["in"])
    p_out = df.model.map(lambda m: PRICES[m]["out"])
    return df.assign(cost=(df.in_tokens * p_in + df.out_tokens * p_out) / 1e6)


def per_config(df):
    rows = []
    for (m, b), g in df.groupby(["model", "budget"]):
        lim = NUMERIC_BUDGET.get(b)
        comp = (g.out_tokens <= 1.1 * lim).mean() if lim else float("nan")
        c1k = g.cost.mean() * 1000
        rows.append({"model": m, "budget": b, "n": len(g), "acc": g.score.mean(), "out_tok": g.out_tokens.mean(),
                     "compliance": comp, "truncated": (g.finish == "length").mean(), "cost_per_1k": c1k,
                     "arena": arena(c1k, g.score.mean())})
    return pd.DataFrame(rows).sort_values("arena", ascending=False)


def oracle(df):
    best = df.sort_values(["score", "cost"], ascending=[False, True]).groupby("id").head(1)
    c1k = best.cost.mean() * 1000
    return {"n": len(best), "acc": best.score.mean(), "cost_per_1k": c1k, "arena": arena(c1k, best.score.mean()),
            "picks": best.groupby(["model", "budget"]).size().sort_values(ascending=False).head(8).to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--pilot_only", action="store_true")
    ap.add_argument("--name", default=None, help="report name (default: split)")
    args = ap.parse_args()
    g = Path(args.root) / "grades"
    df = add_cost(pd.read_parquet(g / f"{args.split}.parquet"))
    if args.pilot_only:
        import json
        pilot = {json.loads(l)["id"] for l in open(Path(args.root) / "data" / "pool.jsonl") if '"pilot": true' in l}
        df = df[df.id.isin(pilot)]
    models = sorted(df.model.unique())
    common = set.intersection(*(set(df[df.model == m].id) for m in models))
    df = df[df.id.isin(common)]
    cfg = per_config(df)
    orc = oracle(df)
    by_cat = df[df.budget == "unlimited"].pivot_table(index="category", columns="model", values="score").round(3)
    lines = [f"# {args.split} report", "", f"Queries graded for all {len(models)} models: {len(common)}", "",
             "## Per (model, budget)", "", cfg.round(4).to_markdown(index=False), "",
             f"## Oracle (best answer per query, cheapest among ties)", "",
             f"acc {orc['acc']:.4f}, cost ${orc['cost_per_1k']:.4f}/1K, Arena {orc['arena'] * 100:.2f}", "",
             f"Most picked: {orc['picks']}", "", "## Accuracy by category (unlimited budget)", "",
             by_cat.to_markdown(), ""]
    (g / f"{args.name or args.split}_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
