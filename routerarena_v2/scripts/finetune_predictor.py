"""Fine-tune a text encoder (ModernBERT-large) to predict the mean score of every (model, budget) action from the
query text: one sigmoid output per action, BCE against the averaged multi-sample labels.

Trained on the `train` part minus a hash-defined validation slice (the same slice train_routers.py uses), so the
validation and held-out predictions are out-of-sample. Writes quality predictions for the pool, RouterArena full and
robustness queries to emb/ft_<name>/{pool,full,robustness}.q.npy plus ids and the action order. Resumable at the
epoch level (checkpoint with model, optimizer, scheduler, RNG). No RouterArena labels are read.
"""
import argparse
import os
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from embed import core_text, routerarena_texts

ORANGE = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ENCODERS = {"modernbert": "models--answerdotai--ModernBERT-large"}


def is_val(qid: str) -> bool:
    return int(hashlib.md5(qid.encode()).hexdigest(), 16) % 100 < 15


def labels(root: Path, splits):
    df = pd.concat([pd.read_parquet(root / "grades" / f"{s}.parquet") for s in splits])
    df["action"] = df.model + "|" + df.budget
    q = df.pivot_table(index="id", columns="action", values="score", aggfunc="mean").dropna()
    part = df.drop_duplicates("id").set_index("id").part.reindex(q.index)
    return q, part


class Head(torch.nn.Module):
    def __init__(self, enc_dir, n_out):
        super().__init__()
        self.enc = AutoModel.from_pretrained(enc_dir, torch_dtype=torch.bfloat16)
        self.out = torch.nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.out(pooled)


def batches(tok, texts, bs, max_len, dev):
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield i, t["input_ids"].to(dev), t["attention_mask"].to(dev)


@torch.no_grad()
def predict(model, tok, texts, max_len, dev):
    model.eval()
    out = []
    for _, ids, mask in batches(tok, texts, 64, max_len, dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(ids, mask)).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--encoder", default="modernbert")
    ap.add_argument("--splits", nargs="+", default=["full", "full_s4"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_name", default=None, help="output dir under emb/ (default ft_<encoder>)")
    args = ap.parse_args()
    root, dev = Path(args.root), "cuda"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = root / "emb" / (args.out_name or f"ft_{args.encoder}")
    out.mkdir(parents=True, exist_ok=True)

    q, part = labels(root, args.splits)
    actions = list(q.columns)
    pool = {json.loads(l)["id"]: core_text(json.loads(l)["prompt"]) for l in open(root / "data" / "pool.jsonl")}
    tr_ids = [i for i in q.index if part[i] == "train" and not is_val(i)]
    enc_dir = str(next((ORANGE / ENCODERS[args.encoder] / "snapshots").iterdir()))
    tok = AutoTokenizer.from_pretrained(enc_dir)
    model = Head(enc_dir, len(actions)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr_ids) + args.bs - 1) // args.bs)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    ck, start = out / "ckpt.pt", 0
    if ck.exists():  # resume
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        random.setstate(s["py_rng"]); np.random.set_state(s["np_rng"]); torch.set_rng_state(s["torch_rng"])
        start = s["epoch"] + 1
        print(f"resumed after epoch {s['epoch']}", flush=True)
    y_all = torch.tensor(q.loc[tr_ids].to_numpy(), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss()
    for ep in range(start, args.epochs):
        order = np.random.permutation(len(tr_ids))
        texts = [pool[tr_ids[k]] for k in order]
        y = y_all[order]
        tot = 0.0
        for i, ids, mask in batches(tok, texts, args.bs, args.max_len, dev):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(ids, mask).float(), y[i:i + args.bs].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(ids)
        val_ids = [i for i in q.index if part[i] == "train" and is_val(i)]
        pv = predict(model, tok, [pool[i] for i in val_ids], args.max_len, dev)
        mse = float(((pv - q.loc[val_ids].to_numpy()) ** 2).mean())
        print(f"epoch {ep}: train bce {tot / len(tr_ids):.4f}, val mse {mse:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state()}, ck)

    (out / "actions.json").write_text(json.dumps(actions))
    ids = list(pool)
    np.save(out / "pool.q.npy", predict(model, tok, [pool[i] for i in ids], args.max_len, dev))
    (out / "pool.ids.json").write_text(json.dumps(ids))
    for name in ("full", "robustness"):
        rids, texts = routerarena_texts(root / "data" / "routerarena" / f"{name}.parquet")
        np.save(out / f"{name}.q.npy", predict(model, tok, texts, args.max_len, dev))
        (out / f"{name}.ids.json").write_text(json.dumps(rids))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
