"""Route RouterArena queries with the router selected on our held-out set (routers/best.joblib).

Routing reads only each query's own content (its embedding of Context + Question + Options); answers are later
generated on RouterArena's official prompt. Output: data/routerarena/plan_<name>.jsonl with id, prompt, model, budget.
"""
import argparse
import os
import json
from collections import Counter
from pathlib import Path

import __main__
import joblib
import numpy as np

import train_routers
from analyze import PRICES

for _name in ("Mlp", "CarrotKnn", "CarrotLinear", "Mirt", "Uni", "Ensemble", "TokenModel"):
    setattr(__main__, _name, getattr(train_routers, _name))  # best.joblib was pickled from train_routers as __main__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--which", nargs="+", default=["full", "robustness"])
    ap.add_argument("--best", default="best.joblib")
    args = ap.parse_args()
    root = Path(args.root)
    best = joblib.load(root / "routers" / args.best)
    row, quality, tokens, actions = best["row"], best["quality"], best["tokens"], best["actions"]
    enc, lam = row["encoder"], row["lam"]
    tok_enc = enc if not isinstance(quality, str) else "embeddinggemma"  # token model was fit on this encoder
    p_in = np.array([PRICES[a.split("|")[0]]["in"] for a in actions])
    p_out = np.array([PRICES[a.split("|")[0]]["out"] for a in actions])
    for name in args.which:
        ids = json.loads((root / "emb" / tok_enc / f"{name}.ids.json").read_text())
        x = np.load(root / "emb" / tok_enc / f"{name}.npy")
        if isinstance(quality, str):  # fine-tuned predictor: precomputed predictions, aligned to ids and actions
            d = root / "emb" / quality
            pos = {i: k for k, i in enumerate(json.loads((d / f"{name}.ids.json").read_text()))}
            cols = [json.loads((d / "actions.json").read_text()).index(a) for a in actions]
            qhat = np.load(d / f"{name}.q.npy")[[pos[i] for i in ids]][:, cols]
        else:
            qhat = quality.predict(x)
        prompts = {json.loads(l)["id"]: json.loads(l)["prompt"]
                   for l in open(root / "data" / "routerarena" / f"{name}_prompts.jsonl")}
        tin = np.array([len(prompts[i]) / 4.0 for i in ids])[:, None]  # rough input-token estimate
        chat = (tin * p_in + tokens.predict(x) * p_out) / 1e6
        choice = train_routers.route(qhat, chat, lam)
        out = root / "data" / "routerarena" / f"plan_{name}.jsonl"
        with open(out, "w") as f:
            for i, c in zip(ids, choice):
                m, b = actions[c].split("|")
                f.write(json.dumps({"id": i, "prompt": prompts[i], "model": m, "budget": b}, ensure_ascii=False) + "\n")
        print(name, len(ids), Counter(actions[c] for c in choice).most_common(), flush=True)


if __name__ == "__main__":
    main()
