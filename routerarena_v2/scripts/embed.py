"""Embed queries with the two non-Chinese encoders (EmbeddingGemma-300m, multilingual-e5-large).

The router sees only the query's own content: our answer-format instructions are stripped from pool prompts, and
RouterArena queries are embedded from their Context + Question + Options (no harness template), so both sides look
alike. Output: emb/<encoder>/<name>.npy (float32, L2-normalized) and emb/<encoder>/<name>.ids.json.
"""
import argparse
import os
import json
import re
from pathlib import Path

import numpy as np

ORANGE = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
ENCODERS = {  # name -> (snapshot dir, encode kwargs)
    "embeddinggemma": ("models--google--embeddinggemma-300m", {"prompt": "task: classification | query: "}),
    "e5-large": ("models--intfloat--multilingual-e5-large", {"prompt": "query: "}),
}
INSTRUCTION_LINES = re.compile(r"^\s*(Think as needed|End your reply|Reply (yes|true|with)|Put the final answer|"
                               r"Write the Python function|Your function must pass).*$", re.I | re.M)


def core_text(prompt: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", INSTRUCTION_LINES.sub("", prompt)).strip()


def pool_texts(root: Path):
    rows = [json.loads(line) for line in open(root / "data" / "pool.jsonl")]
    return [r["id"] for r in rows], [core_text(r["prompt"]) for r in rows]


def routerarena_texts(path: Path):
    import pandas as pd
    df = pd.read_parquet(path)
    texts = []
    for _, r in df.iterrows():
        parts = [str(r["Context"]).strip(), str(r["Question"]).strip()]
        opts = list(r["Options"]) if r["Options"] is not None else []
        if len(opts):
            parts.append("Options:\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts)))
        texts.append("\n\n".join(p for p in parts if p))
    return df["Global Index"].tolist(), texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["pool"], help="pool and/or routerarena parquet names, e.g. full")
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    root = Path(args.root)
    for enc in args.encoders:
        snap, kw = ENCODERS[enc]
        model_dir = next((ORANGE / snap / "snapshots").iterdir())
        model = SentenceTransformer(str(model_dir), device=args.device)
        model.max_seq_length = args.max_len  # the gist of a query is enough for routing; long inputs are slow on CPU
        out = root / "emb" / enc
        out.mkdir(parents=True, exist_ok=True)
        for name in args.which:
            if (out / f"{name}.npy").exists():
                print(f"skip {enc}/{name} (exists)", flush=True)
                continue
            ids, texts = (pool_texts(root) if name == "pool"
                          else routerarena_texts(root / "data" / "routerarena" / f"{name}.parquet"))
            parts = out / f"{name}.parts"
            parts.mkdir(exist_ok=True)
            for c in range(0, len(texts), args.chunk):  # resumable: one saved file per chunk
                f = parts / f"{c:07d}.npy"
                if f.exists():
                    continue
                y = model.encode(texts[c:c + args.chunk], batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True, **kw).astype(np.float32)
                np.save(f, y)
                print(f"{enc}/{name}: {min(c + args.chunk, len(texts))}/{len(texts)}", flush=True)
            x = np.concatenate([np.load(parts / f"{c:07d}.npy") for c in range(0, len(texts), args.chunk)])
            np.save(out / f"{name}.npy", x)
            (out / f"{name}.ids.json").write_text(json.dumps(ids))
            print(f"{enc}/{name}: {x.shape}", flush=True)


if __name__ == "__main__":
    main()
