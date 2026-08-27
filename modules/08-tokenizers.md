# Module 8 — Tokenizers

[Syllabus](../README.md) · Previous: [Module 7](07-datasets.md) · Next: [Module 9 — When to retrain](09-when-to-retrain.md)

---

## Goals

- Encode and decode a sentence
- Batch with padding and truncation
- Use the tokenizer that belongs to the checkpoint

Models do not see strings. They see integer token IDs.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
enc = tok("Hugging Face makes models easy.")
print(enc)                    # input_ids, attention_mask
print(tok.convert_ids_to_tokens(enc["input_ids"]))
print(tok.decode(enc["input_ids"]))
```

## Skills to practice

```python
batch = tok(
    ["short", "a much longer sentence for padding"],
    padding=True,
    truncation=True,
    max_length=32,
    return_tensors="pt",
)
print(batch["input_ids"].shape)
```

| Concept | Meaning |
|---------|---------|
| `input_ids` | Token indices |
| `attention_mask` | 1 = real token, 0 = pad |
| `padding` | Make batch lengths equal |
| `truncation` | Cut to `max_length` |
| Special tokens | `[CLS]`, `[SEP]`, `</s>`, … depend on the model |

**Rule:** always use the tokenizer that belongs to the checkpoint you train or infer with. Mixing tokenizers silently ruins quality.

For decoder-only LLMs, set a pad token if missing:

```python
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
```

## Checkpoint

- [ ] You printed tokens for a sentence
- [ ] You batched two strings with padding

---

Next: [Module 9 — When to retrain](09-when-to-retrain.md)
