"""Train R2 versions of five point-based routers x two encoders and select on the external held-out set only.

Action a = (model, budget). Every router predicts quality q(x, a) for all actions (that is the R2 lift: one head per
(model, budget) instead of one per model); output tokens t(x, a) come from a shared ridge predictor on log tokens, and
cost c(x, a) = (in_tokens * p_in + t * p_out) / 1e6. Routing: argmax_a (1 - lam) * q - lam * c * COST_SCALE.
Hyperparameters and lam are tuned on a 15% validation slice of `train`; `heldout` is used once, for the comparison.
No RouterArena data is read here. Output: routers/selection.md, routers/results.json, routers/<best>.joblib.
"""
import argparse
import os
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

import hashlib

from analyze import PRICES, add_cost, arena


def is_val(qid: str) -> bool:  # same 15% validation slice as finetune_predictor.py
    return int(hashlib.md5(qid.encode()).hexdigest(), 16) % 100 < 15


def ft_predictions(root: Path, name: str, ids, actions):
    """Precomputed quality predictions of a fine-tuned encoder, aligned to (ids, actions); None if absent."""
    d = root / "emb" / f"ft_{name}"
    if not (d / "pool.q.npy").exists():
        return None
    pos = {i: k for k, i in enumerate(json.loads((d / "pool.ids.json").read_text()))}
    cols = [json.loads((d / "actions.json").read_text()).index(a) for a in actions]
    return np.load(d / "pool.q.npy")[[pos[i] for i in ids]][:, cols]

LAMS = [0.0] + list(np.geomspace(1e-4, 0.9, 40))
COST_SCALE = 1000.0  # cost in $ per 1K queries, so lam trades accuracy against $/1K


# ---------------- data ----------------

def load(root: Path, splits, encoder: str):
    df = add_cost(pd.concat([pd.read_parquet(root / "grades" / f"{s}.parquet") for s in splits]))
    df["action"] = df.model + "|" + df.budget
    actions = sorted(df.action.unique())
    q = df.pivot_table(index="id", columns="action", values="score", aggfunc="mean")  # mean over samples
    t = df.pivot_table(index="id", columns="action", values="out_tokens", aggfunc="mean")
    tin = df.pivot_table(index="id", columns="action", values="in_tokens", aggfunc="mean")
    keep = q.dropna().index.intersection(t.dropna().index)
    part = df.drop_duplicates("id").set_index("id").part.reindex(keep)
    cat = df.drop_duplicates("id").set_index("id").category.reindex(keep)
    ids = json.loads((root / "emb" / encoder / "pool.ids.json").read_text())
    x_all = np.load(root / "emb" / encoder / "pool.npy")
    pos = {i: k for k, i in enumerate(ids)}
    x = x_all[[pos[i] for i in keep]]
    return {"ids": np.array(keep), "x": x, "q": q.loc[keep, actions].to_numpy(), "t": t.loc[keep, actions].to_numpy(),
            "tin": tin.loc[keep, actions].to_numpy(), "part": part.to_numpy(), "actions": actions,
            "cat": cat.to_numpy()}


def prices(actions):
    m = [a.split("|")[0] for a in actions]
    return np.array([PRICES[k]["in"] for k in m]), np.array([PRICES[k]["out"] for k in m])


# ---------------- quality predictors (the five bases) ----------------

class Mlp:  # paper's multi-head MLP: one output per (model, budget)
    def __init__(self, seed=0):
        self.m = MLPRegressor(hidden_layer_sizes=(256, 128, 64), learning_rate_init=1e-3, max_iter=200,
                              early_stopping=True, random_state=seed)

    def fit(self, x, q):
        self.m.fit(x, q)
        return self

    def predict(self, x):
        return np.clip(self.m.predict(x), 0, 1)


class CarrotKnn:
    def __init__(self, k=25):
        self.m = KNeighborsRegressor(n_neighbors=k, metric="cosine", weights="distance")

    def fit(self, x, q):
        self.m.fit(x, q)
        return self

    def predict(self, x):
        return self.m.predict(x)


class CarrotLinear:
    def __init__(self, alpha=10.0):
        self.m = Ridge(alpha=alpha)

    def fit(self, x, q):
        self.m.fit(x, q)
        return self

    def predict(self, x):
        return np.clip(self.m.predict(x), 0, 1)


class Mirt:
    """Multidimensional IRT: P(correct) = sigmoid(theta_a . (W x) + b_a), fit by full-batch gradient descent."""

    def __init__(self, dim=16, epochs=400, lr=0.05, l2=1e-3, seed=0):
        self.dim, self.epochs, self.lr, self.l2, self.seed = dim, epochs, lr, l2, seed

    def fit(self, x, q):
        import torch
        torch.manual_seed(self.seed)
        X, Q = torch.tensor(x), torch.tensor(q, dtype=torch.float32)
        self.W = torch.nn.Linear(x.shape[1], self.dim)
        self.theta = torch.nn.Parameter(torch.randn(q.shape[1], self.dim) * 0.1)
        self.b = torch.nn.Parameter(torch.zeros(q.shape[1]))
        opt = torch.optim.Adam(list(self.W.parameters()) + [self.theta, self.b], lr=self.lr, weight_decay=self.l2)
        for _ in range(self.epochs):
            opt.zero_grad()
            logit = self.W(X) @ self.theta.T + self.b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, Q)
            loss.backward()
            opt.step()
        return self

    def predict(self, x):
        import torch
        with torch.no_grad():
            return torch.sigmoid(self.W(torch.tensor(x)) @ self.theta.T + self.b).numpy()


class Uni:
    """UniRouter-style: each action is represented by its mean score on K query clusters; a query is a soft
    assignment over clusters, so the predicted quality is the assignment-weighted cluster accuracy."""

    def __init__(self, k=40, temp=0.05, seed=0):
        self.k, self.temp, self.seed = k, temp, seed

    def fit(self, x, q):
        self.km = KMeans(n_clusters=self.k, n_init=4, random_state=self.seed).fit(x)
        lab = self.km.labels_
        prior = q.mean(0)
        self.prof = np.stack([(q[lab == c].sum(0) + prior) / ((lab == c).sum() + 1) for c in range(self.k)])
        return self

    def predict(self, x):
        d = x @ self.km.cluster_centers_.T / np.linalg.norm(self.km.cluster_centers_, axis=1)
        w = np.exp((d - d.max(1, keepdims=True)) / self.temp)
        return (w / w.sum(1, keepdims=True)) @ self.prof


class Equi:
    """EquiRouter-style (arXiv 2602.03478): query MLP trunk + learnable candidate embedding (model + budget parts),
    scored by a shared head on [h, e, h*e]. Loss: MSE to the (soft) quality labels + a pairwise ranking hinge that
    prefers the candidate with higher label, and among near-ties (|dq| < tol) the cheaper one."""

    def __init__(self, dim=64, epochs=60, lr=1e-3, rank_w=0.5, tol=0.05, seed=0):
        self.dim, self.epochs, self.lr, self.rank_w, self.tol, self.seed = dim, epochs, lr, rank_w, tol, seed
        self.cost_rank = None  # set by caller: per-action mean cost, used for tie-breaks

    def _cand(self, n_actions):
        import torch
        m = sorted({a.split("|")[0] for a in self.actions})
        b = sorted({a.split("|")[1] for a in self.actions})
        mi = torch.tensor([m.index(a.split("|")[0]) for a in self.actions])
        bi = torch.tensor([b.index(a.split("|")[1]) for a in self.actions])
        return len(m), len(b), mi, bi

    def fit(self, x, q):
        import torch
        torch.manual_seed(self.seed)
        nm, nb, self.mi, self.bi = self._cand(q.shape[1])
        self.trunk = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, self.dim))
        self.me, self.be = torch.nn.Embedding(nm, self.dim), torch.nn.Embedding(nb, self.dim)
        self.head = torch.nn.Sequential(torch.nn.Linear(3 * self.dim, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
        params = [*self.trunk.parameters(), *self.me.parameters(), *self.be.parameters(), *self.head.parameters()]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        X, Q = torch.tensor(x, dtype=torch.float32), torch.tensor(q, dtype=torch.float32)
        cost = torch.tensor(self.cost_rank if self.cost_rank is not None else np.zeros(q.shape[1]), dtype=torch.float32)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X)).split(256):
                p = self._score(X[idx])
                loss = torch.nn.functional.mse_loss(torch.sigmoid(p), Q[idx])
                i, j = torch.randint(0, Q.shape[1], (2, 64))
                dq = Q[idx][:, i] - Q[idx][:, j]
                tie = dq.abs() < self.tol
                target = torch.where(tie, torch.sign(cost[j] - cost[i]), torch.sign(dq))  # cheaper wins ties
                margin = p[:, i] - p[:, j]
                rank = torch.relu(0.1 - target * margin)[target != 0].mean() if (target != 0).any() else 0.0
                opt.zero_grad()
                (loss + self.rank_w * rank).backward()
                opt.step()
        return self

    def _score(self, X):
        import torch
        h = self.trunk(X)[:, None, :]
        e = (self.me(self.mi) + self.be(self.bi))[None, :, :].expand(h.shape[0], -1, -1)
        h = h.expand_as(e)
        return self.head(torch.cat([h, e, h * e], -1)).squeeze(-1)

    def predict(self, x):
        import torch
        with torch.no_grad():
            return torch.sigmoid(self._score(torch.tensor(x, dtype=torch.float32))).numpy()


class Ensemble:
    """Sqwish-style: several diverse members; route on mean - kappa * std (uncertainty penalty)."""

    def __init__(self, kappa=0.5):
        self.kappa = kappa

    def fit(self, x, q):
        rng = np.random.default_rng(0)
        self.members = []
        for s in range(5):
            idx = rng.integers(0, len(x), len(x))
            self.members.append(Mlp(seed=s).fit(x[idx], q[idx]))
        self.members += [CarrotKnn().fit(x, q), CarrotLinear().fit(x, q), Mirt().fit(x, q)]
        return self

    def predict(self, x):
        p = np.stack([m.predict(x) for m in self.members])
        return p.mean(0) - self.kappa * p.std(0)


BASES = {"mlp": Mlp, "carrot_knn": CarrotKnn, "carrot_linear": CarrotLinear, "mirt": Mirt, "uni": Uni,
         "ensemble": Ensemble, "equi": Equi}
GRID = {"carrot_knn": [{"k": k} for k in (10, 25, 50, 100)], "carrot_linear": [{"alpha": a} for a in (1, 10, 100)],
        "mirt": [{"dim": d} for d in (8, 32)], "uni": [{"k": k} for k in (20, 40, 80)],
        "ensemble": [{"kappa": k} for k in (0.0, 0.5, 1.0)], "mlp": [{}],
        "equi": [{"rank_w": w} for w in (0.0, 0.5)]}


# ---------------- routing and evaluation ----------------

class TokenModel:
    def fit(self, x, t):
        self.m = Ridge(alpha=10.0).fit(x, np.log1p(t))
        return self

    def predict(self, x):
        return np.expm1(self.m.predict(x)).clip(1, None)


# RouterArena's 8,400 queries per our category (public dataset composition only; no labels or scores):
# MMLU-Pro+MMLU+ArcMMLU+GeoBench+MusicTheory+Geography -> knowledge_mcq, OpenTDB -> trivia, QANTA -> quizbowl,
# PubMedQA+MedMCQA -> medical, SuperGLUE+NarrativeQA -> nlu, LiveCodeBench -> code, ETHICS, WMT19 -> translation,
# MathQA+AsDiv+FinQA+MATH+AIME+GSM8K -> math, ChessInstruct -> chess, SocialIQA -> commonsense.
RA_MIX = {"knowledge_mcq": 3701, "trivia": 887, "quizbowl": 644, "medical": 770, "nlu": 826, "code": 385,
          "ethics": 283, "translation": 257, "math": 438, "chess": 148, "commonsense": 61}


def ra_weights(cats):
    """Per-query weights so each category counts as much as it does in RouterArena."""
    cats = np.asarray(cats)
    w = np.zeros(len(cats))
    for c in set(cats):
        m = cats == c
        w[m] = RA_MIX.get(c, 0) / RA_MIX_TOTAL / m.mean()
    return w / w.mean()


RA_MIX_TOTAL = sum(RA_MIX.values())
D_LOG = math.log2(200) - math.log2(0.0044)


def route(qhat, chat, policy):
    """policy: ("lin", lam) | ("log", lam) | ("grad", w). A bare float is the old linear lam."""
    kind, v = ("lin", policy) if isinstance(policy, (int, float)) else policy
    if kind == "log":
        return np.argmax((1 - v) * qhat - v * np.log10(np.maximum(chat * COST_SCALE, 1e-6)), axis=1)
    if kind == "grad":
        return np.argmax(qhat - v * chat * COST_SCALE, axis=1)
    return np.argmax((1 - v) * qhat - v * chat * COST_SCALE, axis=1)


def realized(choice, q, cost, w=None):
    r = np.arange(len(choice))
    w = np.ones(len(choice)) if w is None else w
    acc = float(np.average(q[r, choice], weights=w))
    c1k = float(np.average(cost[r, choice], weights=w)) * 1000
    return acc, c1k, arena(c1k, acc)


def arena_grad_weight(acc, c1k, beta=0.1):
    """Marginal $/1K-cost penalty per unit accuracy implied by the Arena formula at (acc, c1k)."""
    C = (math.log2(200) - math.log2(max(c1k, 0.0044))) / D_LOG
    dS_dA = (1 + beta) * C * C / (beta * acc + C) ** 2
    dS_dC = (1 + beta) * beta * acc * acc / (beta * acc + C) ** 2
    dC_dc = 1.0 / (max(c1k, 1e-6) * math.log(2) * D_LOG)
    return dS_dC * dC_dc / dS_dA


def audc(qhat, chat, q, cost, cmin=1e-3, cmax=10.0):
    """Area under the (log10 $/1K, accuracy) frontier traced by lam, normalized to [0, 1] over a fixed range."""
    pts = sorted(realized(route(qhat, chat, lam), q, cost)[1::-1] for lam in LAMS)  # (c1k, acc)
    xs = np.log10(np.clip([p[0] for p in pts], cmin, cmax))
    best, area = 0.0, 0.0
    grid = np.linspace(math.log10(cmin), math.log10(cmax), 200)
    for g in grid:
        best = max([a for xx, a in zip(xs, [p[1] for p in pts]) if xx <= g] + [best])
        area += best
    return area / len(grid)


def tune_lambda(qhat, chat, q, cost, w=None):
    """Best policy on validation by the (RouterArena-mix weighted) Arena score: linear lam on a coarse grid refined
    around its best point, the same on log cost, and the Arena-gradient fixed point."""
    score = lambda pol: realized(route(qhat, chat, pol), q, cost, w)[2]
    cands = []
    for kind in ("lin", "log"):
        grid = LAMS if kind == "lin" else [0.0] + list(np.geomspace(1e-3, 0.9, 40))
        best = max(grid, key=lambda v: score((kind, v)))
        lo, hi = max(best / 3, 1e-5), min(best * 3 if best > 0 else 1e-3, 0.95)
        fine = [best] + list(np.geomspace(lo, hi, 25))
        cands.append(max(((kind, v) for v in fine), key=score))
    wgt = 0.0  # Arena-gradient: iterate weight <- implied marginal trade-off at the realized operating point
    for _ in range(30):
        acc, c1k, _ = realized(route(qhat, chat, ("grad", wgt)), q, cost, w)
        new = arena_grad_weight(acc, c1k)
        if abs(new - wgt) < 1e-6:
            break
        wgt = new
    cands.append(("grad", wgt))
    return max(cands, key=score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["full"])
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _p2")
    ap.add_argument("--ft", nargs="*", default=[], help="fine-tuned predictors to include, e.g. modernbert")
    ap.add_argument("--weighted", type=int, default=1, help="weight val/heldout by RouterArena's category mix")
    ap.add_argument("--bases", nargs="*", default=None, help="subset of base routers to run (default all)")
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--encoders", nargs="+", default=["embeddinggemma", "e5-large"])
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "routers"
    out.mkdir(exist_ok=True)
    results, best = [], None
    for enc in args.encoders:
        d = load(root, args.splits, enc)
        p_in, p_out = prices(d["actions"])
        tr_all = d["part"] == "train"
        ho = d["part"] == "heldout"
        val = tr_all & np.array([is_val(i) for i in d["ids"]])
        tr = tr_all & ~val
        wv = ra_weights(d["cat"][val]) if args.weighted else None  # RouterArena category mix
        wh = ra_weights(d["cat"][ho]) if args.weighted else None
        cost = (d["tin"] * p_in + d["t"] * p_out) / 1e6
        tok = TokenModel().fit(d["x"][tr], d["t"][tr])
        chat = lambda m: (d["tin"][m] * p_in + tok.predict(d["x"][m]) * p_out) / 1e6
        for name, cls in BASES.items():
            if args.bases is not None and name not in args.bases:
                continue
            scored = []
            for hp in GRID[name]:
                model = cls(**hp)
                if name == "equi":
                    model.actions, model.cost_rank = d["actions"], cost[tr].mean(0)
                model = model.fit(d["x"][tr], d["q"][tr])
                qv = model.predict(d["x"][val])
                lam = tune_lambda(qv, chat(val), d["q"][val], cost[val], wv)
                scored.append((realized(route(qv, chat(val), lam), d["q"][val], cost[val], wv)[2], hp, lam))
            _, hp, lam = max(scored, key=lambda s: s[0])
            model = cls(**hp)
            if name == "equi":
                model.actions, model.cost_rank = d["actions"], cost[tr_all].mean(0)
            model = model.fit(d["x"][tr_all], d["q"][tr_all])  # refit on all of train
            qh = model.predict(d["x"][ho])
            acc, c1k, ar = realized(route(qh, chat(ho), lam), d["q"][ho], cost[ho], wh)
            row = {"encoder": enc, "router": name, "hp": hp, "lam": lam, "acc": acc, "cost_per_1k": c1k,
                   "arena": ar, "arena_unweighted": realized(route(qh, chat(ho), lam), d["q"][ho], cost[ho])[2],
                   "audc": audc(qh, chat(ho), d["q"][ho], cost[ho])}
            results.append(row)
            print(json.dumps(row), flush=True)
            if best is None or ar > best[0]["arena"]:
                best = (row, model, tok, d["actions"])
        for ft in args.ft if enc == args.encoders[0] else []:  # text-based, so evaluated once
            P = ft_predictions(root, ft, d["ids"], d["actions"])
            if P is None:
                print(f"no predictions for ft_{ft}", flush=True)
                continue
            lam = tune_lambda(P[val], chat(val), d["q"][val], cost[val], wv)
            acc, c1k, ar = realized(route(P[ho], chat(ho), lam), d["q"][ho], cost[ho], wh)
            row = {"encoder": f"ft_{ft}", "router": f"ft_{ft}", "hp": {}, "lam": lam, "acc": acc, "cost_per_1k": c1k,
                   "arena": ar, "arena_unweighted": realized(route(P[ho], chat(ho), lam), d["q"][ho], cost[ho])[2],
                   "audc": audc(P[ho], chat(ho), d["q"][ho], cost[ho])}
            results.append(row)
            print(json.dumps(row), flush=True)
            if ar > best[0]["arena"]:
                best = (row, f"ft_{ft}", tok, d["actions"])
        # reference points on heldout: best single action and oracle
        single = [realized(np.full(ho.sum(), j), d["q"][ho], cost[ho], wh) for j in range(len(d["actions"]))]
        j = int(np.argmax([s[2] for s in single]))
        ob = np.array([np.lexsort((cost[ho][i], -d["q"][ho][i]))[0] for i in range(ho.sum())])
        results.append({"encoder": enc, "router": f"single:{d['actions'][j]}", "acc": single[j][0],
                        "cost_per_1k": single[j][1], "arena": single[j][2]})
        results.append({"encoder": enc, "router": "oracle", **dict(zip(["acc", "cost_per_1k", "arena"],
                                                                         realized(ob, d["q"][ho], cost[ho], wh)))})
    row, model, tok, actions = best
    joblib.dump({"row": row, "quality": model, "tokens": tok, "actions": actions}, out / f"best{args.tag}.joblib")
    (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=1, default=str))
    tab = pd.DataFrame(results)
    tab["arena"] = tab["arena"] * 100
    md = ["# Router selection (external held-out only; Arena weighted by RouterArena category mix)", "",
          f"Selected: **{row['router']} + {row['encoder']}** (policy={row['lam']}, hp={row['hp']}): "
          f"acc {row['acc']:.4f}, ${row['cost_per_1k']:.4f}/1K, Arena {row['arena'] * 100:.2f}", "",
          tab.sort_values("arena", ascending=False).round(4).to_markdown(index=False), ""]
    (out / f"selection{args.tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
