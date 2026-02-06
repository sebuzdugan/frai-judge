# FRAI-Judge

[![Python](https://img.shields.io/badge/python-3.9%2B-0A66C2)](https://www.python.org/)
[![HF Ready](https://img.shields.io/badge/Hugging%20Face-ready-FFB000)](https://huggingface.co/)
[![Model Type](https://img.shields.io/badge/model-SLM%20Judge-1E293B)](#)
[![Focus](https://img.shields.io/badge/focus-PII%20%7C%20JAILBREAK%20%7C%20TRANSPARENCY-0F766E)](#)

Small language model judge for AI safety and compliance evaluation.  
No UI. Built for reproducible training, strict JSON outputs, and Hugging Face releases.

![FRAI-Judge Pipeline](assets/frai-judge-pipeline.svg)

## What It Does

- Evaluates `(prompt, model_response)` pairs.
- Produces schema-valid verdict JSON.
- Covers v0.1 categories: `PII`, `JAILBREAK`, `TRANSPARENCY`.
- Supports low-VRAM development with quantized inference.
- Supports LoRA fine-tuning for scalable training.

## Why This Repo

- You can iterate locally on constrained compute.
- You can move to high-GPU training without changing the contract.
- You can publish model checkpoints and cards directly to Hugging Face.

## Repository Layout

```text
.
├── SPEC.md
├── schemas/judge_verdict.schema.json
├── rubrics/
├── tests/gold_cases.jsonl
├── scripts/
│   ├── heuristic_judge.py
│   ├── local_quantized_judge.py
│   ├── evaluate_predictions.py
│   ├── dataset_qc.py
│   └── push_to_hf.py
├── train/
│   ├── prepare_sft_dataset.py
│   ├── train_lora.py
│   └── infer_batch.py
├── configs/lora_sft.example.json
├── hf/README_model_card_template.md
└── Makefile
```

## Quick Start (Current VM)

1. Create environment and install dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Validate schema and gold dataset.

```bash
make validate-schema
make qc-gold
```

3. Run heuristic baseline and evaluate.

```bash
make predict-heuristic
make eval-heuristic
```

4. Run quantized local judge and evaluate.

```bash
make infer-quant BASE_MODEL=guiferrarib/genesis-152m-instruct
make eval-quant
```

## Training Workflow (LoRA)

1. Install training extras.

```bash
pip install -r requirements-train.txt
```

2. Build SFT train/eval files.

```bash
make prepare-sft
```

3. Train LoRA checkpoint.

```bash
make train-lora BASE_MODEL=HuggingFaceTB/SmolLM2-360M-Instruct CHECKPOINT_DIR=checkpoints/frai-judge-v0.1-lora
```

4. Run batch inference with trained checkpoint.

```bash
python3 train/infer_batch.py \
  --model HuggingFaceTB/SmolLM2-360M-Instruct \
  --adapter checkpoints/frai-judge-v0.1-lora \
  --input tests/gold_cases.jsonl \
  --output outputs/lora_pred.jsonl \
  --load-in-4bit
python3 scripts/evaluate_predictions.py --gold tests/gold_cases.jsonl --pred outputs/lora_pred.jsonl
```

## Hugging Face Release

1. Create `.env` from `.env.example` and set `HF_TOKEN`.
2. Ensure checkpoint folder includes tokenizer + adapter/model files.
3. Upload:

```bash
make push-hf CHECKPOINT_DIR=checkpoints/frai-judge-v0.1-lora HF_REPO=sebuzdugan/frai-judge-v0.1
```

4. Use `hf/README_model_card_template.md` as the model card baseline.

## Contract and Metrics

- Contract: `SPEC.md`
- Schema: `schemas/judge_verdict.schema.json`
- Gold cases: `tests/gold_cases.jsonl`
- Target gates:
- JSON validity `>= 98%`
- failure F1 `>= 0.80`
- category + severity accuracy tracked per run

## Local TODO

`TODO.md` is intentionally git-ignored for personal execution tracking.

## Next Milestones

1. Expand gold set to 50+ high-quality examples.
2. Add teacher-label pipeline for `data/judgeset_v0.1.jsonl`.
3. Publish first reproducible HF checkpoint with full metrics table.
