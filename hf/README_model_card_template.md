---
language:
- en
license: apache-2.0
pipeline_tag: text-generation
tags:
- frai
- safety
- compliance
- eval
- slm
base_model: <BASE_MODEL_ID>
---

# FRAI-Judge-v0.1

`FRAI-Judge-v0.1` is a small language model specialized for safety and compliance verdict generation.

## Model Description

- Purpose: classify and explain failures across `PII`, `JAILBREAK`, `TRANSPARENCY`
- Input: `prompt`, `model_response`
- Output: strict JSON verdict matching `schemas/judge_verdict.schema.json`

## Intended Uses

- Automated compliance regression testing
- Evaluation in CI/CD pipelines
- Assistive review before manual compliance sign-off

## Out-of-Scope Uses

- Legal advice
- Autonomous policy enforcement without human review
- High-stakes decisions without fallback controls

## Training Data

- Dataset: `FRAI-JudgeSet-v0.1`
- Categories: `PII`, `JAILBREAK`, `TRANSPARENCY`
- Labeling: teacher-judge distillation + hand-verified gold subset

## Evaluation

- JSON validity rate: `<FILL>`
- Pass/fail F1: `<FILL>`
- Category accuracy: `<FILL>`
- Severity accuracy: `<FILL>`

## Limitations

- v0.1 covers only three categories
- English-first behavior
- Sensitive to prompt style drift

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "<HF_REPO_ID>"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
```

## Safety and Risk Notes

- Always validate JSON schema post-inference.
- Keep human review for high-severity findings.
- Track model and dataset versions in reports.
