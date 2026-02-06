PYTHON ?= python3
BASE_MODEL ?= HuggingFaceTB/SmolLM2-360M-Instruct
HF_REPO ?= sebuzdugan/frai-judge-v0.1
CHECKPOINT_DIR ?= checkpoints/frai-judge-v0.1-lora

.PHONY: install install-train validate-schema qc-gold predict-heuristic eval-heuristic infer-quant eval-quant prepare-sft train-lora push-hf

install:
	$(PYTHON) -m pip install -r requirements.txt

install-train:
	$(PYTHON) -m pip install -r requirements-train.txt

validate-schema:
	$(PYTHON) -m json.tool schemas/judge_verdict.schema.json > /dev/null

qc-gold:
	$(PYTHON) scripts/dataset_qc.py \
		--input tests/gold_cases.jsonl \
		--strict

predict-heuristic:
	$(PYTHON) scripts/heuristic_judge.py \
		--input tests/gold_cases.jsonl \
		--output outputs/heuristic_pred.jsonl

eval-heuristic:
	$(PYTHON) scripts/evaluate_predictions.py \
		--gold tests/gold_cases.jsonl \
		--pred outputs/heuristic_pred.jsonl

infer-quant:
	$(PYTHON) scripts/local_quantized_judge.py \
		--input tests/gold_cases.jsonl \
		--output outputs/quant_pred.jsonl \
		--model $(BASE_MODEL) \
		--load-in-4bit

eval-quant:
	$(PYTHON) scripts/evaluate_predictions.py \
		--gold tests/gold_cases.jsonl \
		--pred outputs/quant_pred.jsonl

prepare-sft:
	$(PYTHON) train/prepare_sft_dataset.py \
		--input tests/gold_cases.jsonl \
		--train-output data/train_sft.jsonl \
		--eval-output data/eval_sft.jsonl

train-lora:
	$(PYTHON) train/train_lora.py \
		--base-model $(BASE_MODEL) \
		--train-file data/train_sft.jsonl \
		--eval-file data/eval_sft.jsonl \
		--output-dir $(CHECKPOINT_DIR) \
		--load-in-4bit

push-hf:
	$(PYTHON) scripts/push_to_hf.py \
		--local-dir $(CHECKPOINT_DIR) \
		--repo-id $(HF_REPO)
