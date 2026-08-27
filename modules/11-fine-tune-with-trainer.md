# Module 11 — Fine-tune a classifier with `Trainer`

[Syllabus](../README.md) · Previous: [Module 10](10-prepare-training-data.md) · Next: [Module 12 — LoRA / QLoRA](12-lora-qlora.md)

---

## Goals

- Tokenize a classification dataset
- Attach a classification head to a pretrained encoder
- Train, evaluate, save, and run a local `pipeline`

This is the canonical “retrain a model” path for encoder models.

## 11.1 Tokenize the dataset

```python
from datasets import load_dataset
from transformers import AutoTokenizer

model_id = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(model_id)
raw = load_dataset("stanfordnlp/imdb")
raw = raw.shuffle(seed=42)
# keep it small for a first run
train = raw["train"].select(range(2000))
eval_ = raw["test"].select(range(500))

def tokenize(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=256)

train = train.map(tokenize, batched=True, remove_columns=["text"])
eval_ = eval_.map(tokenize, batched=True, remove_columns=["text"])
train = train.rename_column("label", "labels")
eval_ = eval_.rename_column("label", "labels")
train.set_format("torch")
eval_.set_format("torch")
```

## 11.2 Load a classification head

```python
from transformers import AutoModelForSequenceClassification

id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {"NEGATIVE": 0, "POSITIVE": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)
```

The Hub checkpoint was pretrained for MLM, not IMDB. `from_pretrained` **replaces** the last classification layer when `num_labels` differs. That new head is randomly initialized — this is expected.

## 11.3 Train

```python
import evaluate
import numpy as np
from transformers import TrainingArguments, Trainer

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)

args = TrainingArguments(
    output_dir="./checkpoints/imdb-distilbert",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=20,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",          # skip wandb unless you want it
    fp16=False,                # True if you have NVIDIA GPU
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train,
    eval_dataset=eval_,
    processing_class=tok,
    compute_metrics=compute_metrics,
)

trainer.train()
print(trainer.evaluate())
trainer.save_model("./models/imdb-distilbert")
tok.save_pretrained("./models/imdb-distilbert")
```

## 11.4 Use the fine-tuned model

```python
from transformers import pipeline

clf = pipeline("text-classification", model="./models/imdb-distilbert")
print(clf("A warm, funny, beautifully acted film."))
```

## Typical knobs

| Knob | Starting point |
|------|----------------|
| `learning_rate` | `2e-5` to `5e-5` for full fine-tune of BERT-family |
| `num_train_epochs` | 2–4; stop when eval stops improving |
| `per_device_train_batch_size` | As large as VRAM allows; else lower it |
| `max_length` | 128–512; longer = more memory |
| Overfitting | Eval loss up, train loss down → more dropout, fewer epochs, more data |

If CUDA OOM: cut batch size, cut `max_length`, or use LoRA ([Module 12](12-lora-qlora.md)).

## Checkpoint

- [ ] Training ran at least 1 epoch
- [ ] Eval accuracy printed
- [ ] Local `pipeline` loads your folder

---

Next: [Module 12 — LoRA / QLoRA](12-lora-qlora.md)
