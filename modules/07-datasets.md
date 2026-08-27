# Module 7 — Datasets

[Syllabus](../README.md) · Previous: [Module 6](06-inference-with-transformers.md) · Next: [Module 8 — Tokenizers](08-tokenizers.md)

---

## Goals

- Load a Hub dataset and inspect rows/features
- Slice, map, and filter
- Build a dataset from CSV or Python
- Save locally or push to the Hub

```python
from datasets import load_dataset, Dataset

ds = load_dataset("stanfordnlp/imdb")
print(ds)
print(ds["train"][0])
print(ds["train"].features)
```

## 7.1 Inspect and slice

```python
small = ds["train"].shuffle(seed=42).select(range(1000))
print(small[0:3])
```

## 7.2 Map, filter, cast

```python
def add_length(example):
    example["n_chars"] = len(example["text"])
    return example

small = small.map(add_length)
long_only = small.filter(lambda x: x["n_chars"] > 200)
```

`map` can run batched and multi-process (`batched=True`, `num_proc=4`). That matters on large corpora.

## 7.3 From local files / memory

```python
# CSV / JSON / parquet
local = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})

# Python lists
mine = Dataset.from_dict(
    {
        "text": ["great product", "broke on day one"],
        "label": [1, 0],
    }
)
```

## 7.4 Save and reload

```python
small.save_to_disk("./data/imdb-small")
# later
from datasets import load_from_disk
small = load_from_disk("./data/imdb-small")
```

Push to the Hub (Write token):

```python
small.push_to_hub("<you>/imdb-small")
```

## Checkpoint

- [ ] You loaded a Hub dataset and printed one row
- [ ] You created a `Dataset` from a Python dict

---

Next: [Module 8 — Tokenizers](08-tokenizers.md)
