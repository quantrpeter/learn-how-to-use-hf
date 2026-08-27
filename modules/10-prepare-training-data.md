# Module 10 — Prepare training data

[Syllabus](../README.md) · Previous: [Module 9](09-when-to-retrain.md) · Next: [Module 11 — Trainer](11-fine-tune-with-trainer.md)

---

## Goals

- Format classification rows (`text`, `label`)
- Format chat/instruction rows
- Create a held-out eval split and check quality

Garbage labels in → garbage model out. Do this before touching `Trainer`.

## 10.1 Text classification schema

Need columns the model can use. Typical:

```text
text,label
"I loved the battery life",1
"It crashed twice",0
```

Labels should be **ints** `0 .. num_labels-1` or ClassLabel. Keep a `label2id` map and never shuffle that mapping between train and eval.

```python
from datasets import load_dataset

raw = load_dataset("stanfordnlp/imdb")
# imdb already has text + label (0 neg, 1 pos)
```

## 10.2 Instruction / chat schema (LLMs)

Two common formats.

**Alpaca-style:**

```json
{"instruction": "Translate to French", "input": "hello", "output": "bonjour"}
```

**Chat messages (preferred for instruct models):**

```json
{
  "messages": [
    {"role": "system", "content": "You are a support agent."},
    {"role": "user", "content": "My order never arrived."},
    {"role": "assistant", "content": "I'm sorry. Please share your order ID."}
  ]
}
```

Keep train and a held-out **eval** split. If you have one file:

```python
split = raw["train"].train_test_split(test_size=0.1, seed=42)
train_ds, eval_ds = split["train"], split["test"]
```

## 10.3 Leakage and quality

- No eval examples inside train
- Deduplicate near-identical rows
- Strip HTML / PII if you will publish
- Check class balance
- Read 20 random rows yourself

## Checkpoint

- [ ] You have train + eval
- [ ] You know label meaning (or chat roles)
- [ ] You read samples by hand

---

Next: [Module 11 — Fine-tune with Trainer](11-fine-tune-with-trainer.md)
