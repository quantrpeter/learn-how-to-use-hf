# Module 14 — Evaluate, save, publish

[Syllabus](../README.md) · Previous: [Module 13](13-llm-sft-with-trl.md) · Next: [Module 15 — Spaces](15-spaces-and-demos.md)

---

## Goals

- Pick metrics that match the task
- Save tokenizer + config + weights together
- Push a repo and write a model card

## 14.1 Evaluation

Classification: accuracy, F1, confusion matrix.

```python
import evaluate
f1 = evaluate.load("f1")
```

Generation: do not trust loss alone. Read outputs.

- Exact format tests (JSON valid? required fields?)
- Small human rubric (correct / partial / wrong)
- For RAG/QA: exact match / F1 on spans
- For chat: held-out prompts, side-by-side vs base model

## 14.2 What to save

Always save **tokenizer + config + weights** together:

```python
trainer.save_model(out_dir)
tok.save_pretrained(out_dir)
```

Prefer `safetensors` (Trainer default). Keep `TrainingArguments` / a `train_config.json` so you can reproduce.

## 14.3 Push to the Hub

```python
from transformers import TrainingArguments

# during training
args = TrainingArguments(..., push_to_hub=True, hub_model_id="<you>/imdb-distilbert")

# or after
trainer.push_to_hub()
# or
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="./models/imdb-distilbert", repo_id="<you>/imdb-distilbert")
```

CLI equivalent:

```bash
hf repo create imdb-distilbert --type model
hf upload imdb-distilbert ./models/imdb-distilbert
```

## 14.4 Write a model card (`README.md` in the repo)

Minimum sections:

- Base model
- Training data (name, size, license, what you changed)
- Intended use and out-of-scope use
- Metrics on a named eval split
- Hyperparameters (LR, epochs, LoRA rank, max length)
- Hardware
- License of **your** artifact (must respect the base license)

The website “Write a model card” button scaffolds this.

## Checkpoint

- [ ] Local folder reloads with `pipeline` or `from_pretrained`
- [ ] Repo exists on the Hub with a short model card

---

Next: [Module 15 — Spaces and demos](15-spaces-and-demos.md)
