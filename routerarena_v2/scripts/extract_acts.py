"""Prefill-activation features (SharedTrunkNet idea, arXiv 2603.20895): run one prompt-only forward pass of an
open-weight LLM over each query and keep mean-pooled residual-stream activations of a few middle layers.

No fine-tuning: the LLM is frozen and only reads the query. Texts are the same as embed.py (our pool prompts without
answer-format lines; RouterArena Context + Question + Options), wrapped in the model's chat template. Output per layer:
emb/act_<model>_L<layer>/<name>.npy (float32, L2-normalized) + .ids.json, in the same layout as embed.py, so every
router in train_routers.py can use them as an "encoder". Resumable: one saved chunk per 512 texts.
"""
import argparse
import os
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from embed import pool_texts, routerarena_texts

ORANGE = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
MODELS = {"gemma-4-31b": "models--google--gemma-4-31B-it", "gpt-oss-20b": "models--openai--gpt-oss-20b"}


def load_model(path):
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise
        from transformers import AutoModelForImageTextToText  # multimodal checkpoints (gemma-4)
        return AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")


@torch.no_grad()
def encode(model, tok, texts, layers, max_len, bs):
    outs = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in texts[i:i + bs]]
        b = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                add_special_tokens=False).to("cuda")
        hs = model(**b, output_hidden_states=True, use_cache=False).hidden_states
        m = b["attention_mask"][..., None].float()
        for l in layers:
            v = (hs[l].float() * m).sum(1) / m.sum(1)
            outs[l].append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
    return {l: np.concatenate(v) for l, v in outs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--which", nargs="+", default=["pool", "full", "robustness"])
    ap.add_argument("--root", default=os.environ.get("R2_ROOT", "r2_data"))
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.25, 0.5, 0.75], help="layer depth fractions")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()
    root = Path(args.root)
    path = str(next((ORANGE / MODELS[args.model] / "snapshots").iterdir()))
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(path).eval()
    n_layers = getattr(model.config, "num_hidden_layers", None) or model.config.text_config.num_hidden_layers
    layers = sorted({max(1, round(f * n_layers)) for f in args.fracs})
    print(f"{args.model}: {n_layers} layers, using {layers}", flush=True)
    for name in args.which:
        ids, texts = (pool_texts(root) if name == "pool"
                      else routerarena_texts(root / "data" / "routerarena" / f"{name}.parquet"))
        dirs = {l: root / "emb" / f"act_{args.model}_L{l}" for l in layers}
        if all((d / f"{name}.npy").exists() for d in dirs.values()):
            print(f"skip {name}", flush=True)
            continue
        parts = root / "emb" / f"act_{args.model}_parts" / name
        parts.mkdir(parents=True, exist_ok=True)
        for c in range(0, len(texts), args.chunk):
            if all((parts / f"L{l}_{c:07d}.npy").exists() for l in layers):
                continue
            res = encode(model, tok, texts[c:c + args.chunk], layers, args.max_len, args.bs)
            for l in layers:
                np.save(parts / f"L{l}_{c:07d}.npy", res[l].astype(np.float32))
            print(f"{name}: {min(c + args.chunk, len(texts))}/{len(texts)}", flush=True)
        for l, d in dirs.items():
            d.mkdir(parents=True, exist_ok=True)
            x = np.concatenate([np.load(parts / f"L{l}_{c:07d}.npy") for c in range(0, len(texts), args.chunk)])
            np.save(d / f"{name}.npy", x)
            (d / f"{name}.ids.json").write_text(json.dumps(ids))
        print(f"{name}: done {len(ids)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
