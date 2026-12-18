# R2-Router on RouterArena: resubmission pipeline

This directory holds the code for the R2-Router resubmission to the
[RouterArena](https://github.com/RouteWorks/RouterArena) leaderboard
([RouteWorks/RouterArena#284](https://github.com/RouteWorks/RouterArena/pull/284)), which addresses
[#258](https://github.com/RouteWorks/RouterArena/issues/258).

The earlier submission (`../reproduce/routerarena*.sh`, `../scripts/`) fit a KNN router on RouterArena's `sub_10`
split and was removed from the leaderboard for that reason. This pipeline does not use RouterArena queries, labels,
prompt templates or configs for training, tuning, or choosing between versions.

## What it does

1. **Query pool** (`build_pool.py`). About 9k queries from 18 public datasets (train/validation splits only;
   MMLU-Pro uses validation plus WebInstruct-verified). Prompts are written in our own wording. The category mix
   follows RouterArena's category proportions. 80% of the queries train the router and 20% are an external
   held-out set.
2. **Answers** (`generate.py`). Six open-weight models, served locally with vLLM, answer every query under four
   output-length budgets: `concise`, 200, 500 and unlimited. The budget is a length instruction in the system prompt.
   Thinking is off where the chat template allows it. gpt-oss runs with `reasoning_effort=low`. Sampling follows
   each model's `generation_config.json`. That gives 24 actions, one per (model, budget).
3. **Grading** (`grade.py`). Rule-based graders only, with no LLM judge: option letter, number (1% tolerance),
   `\boxed{}`, short answer (aliases or token F1 >= 0.6), label, chrF for translation, and unit tests for code.
4. **Features** (`embed.py`, optional `extract_acts.py`, `finetune_predictor.py`). Query embeddings from
   EmbeddingGemma-300m and multilingual-e5-large. The activation features and the fine-tuned ModernBERT
   predictor are experiments. They were not used in the submitted version.
5. **Routers** (`train_routers.py`). R2 versions of point-based routers: CARROT (KNN, linear), MIRT, UniRouter
   (cluster profile), a multi-head MLP, a mean-minus-std ensemble and an EquiRouter-style ranker. Each predicts
   quality for all 24 (model, budget) actions. A shared ridge model predicts output tokens.
   - Cost: c = (in_tokens · p_in + out_tokens · p_out) / 1e6, with OpenRouter list prices or RouterArena's local
     size-based price rule.
   - Routing picks argmax over a of (1 − λ)·q − λ·c.
   - λ and hyperparameters are tuned on a 15% validation slice of the training queries. The router is chosen once,
     on the external held-out set, by Arena score with RouterArena's category weights.
6. **RouterArena files** (`route_ra.py`, `make_predictions.py`). Each RouterArena query is routed from its own
   Context + Question + Options. The chosen (model, budget) answers the official prompt, and the prediction files
   are written in RouterArena's format.

`analyze.py` holds the price table and the per-(model, budget) accuracy, cost and Arena-score summaries.

## Models

| Model | RouterArena name |
|---|---|
| gpt-oss-120b | `openai/gpt-oss-120b` |
| gpt-oss-20b | `gpt-oss-20b` |
| Gemma-4-31B-it | `google/gemma-4-31b-it` |
| Gemma-4-26B-A4B-it | `google/gemma-4-26b-a4b-it` |
| Nemotron-3.5-Lightning-30B-A3B | `nvidia/nemotron-3.5-lightning` |
| Granite-4.2-30B | `ibm-granite/granite-4.2-30b` |

## Submitted version (PR #284)

UniRouter-R2 with EmbeddingGemma-300m features (k = 80, λ = 0.087). It was selected on our held-out set, where it
scored accuracy 0.784, $0.126 per 1K queries, and Arena 77.40 (unweighted).

## Running it

Set `R2_ROOT` (data, answers, grades, embeddings and routers; default `./r2_data`) and `HF_HUB_CACHE` (a
Hugging Face hub cache that contains the model snapshots). Then run from `scripts/`:

```bash
pip install "huggingface_hub<2" datasets pandas pyarrow scikit-learn sentence-transformers "transformers<6" \
    torch sacrebleu rouge-score joblib          # plus vllm for generate.py, accelerate for extract_acts.py

python build_pool.py --out $R2_ROOT/data                       # data/pool.jsonl, data/sources.json
python generate.py --model gemma-4-31b --split full            # once per model (GPU, vLLM)
python generate.py --model gemma-4-31b --split full --n 4      # optional extra samples -> gen/<m>/full_s4
python grade.py --split full                                   # grades/full.parquet
python analyze.py --split full                                 # per-action accuracy / cost table
python embed.py --encoders embeddinggemma e5-large --which pool
python train_routers.py --splits full                          # routers/selection.md, routers/best.joblib
```

For the RouterArena files, first build RouterArena's local dataset files with its own
`scripts/process_datasets/prep_datasets.py`. Copy `full.parquet` and `robustness.parquet` and the official
prompts to `$R2_ROOT/data/routerarena/`. Then run:

```bash
python embed.py --encoders embeddinggemma --which full robustness
python route_ra.py                                             # data/routerarena/plan_{full,robustness}.jsonl
python generate.py --model <m> --split ra_full                 # answers only the routed rows, per model
python make_predictions.py                                     # ra_pred/r2-router*.json + config
```

Check the files with RouterArena's `router_inference/check_config_prediction_files.py`.
