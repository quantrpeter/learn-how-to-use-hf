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

Twenty well-known Hub datasets (swap the id in `load_dataset(...)`). Read the dataset card for license, splits, and how the data was collected.

| Dataset | What it is |
|---------|------------|
| [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb) | 50k movie reviews, binary sentiment. This course’s default classifier set. |
| [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue) | GLUE: nine English NLU tasks (SST-2, MNLI, QQP, …). Pick a config, e.g. `load_dataset("nyu-mll/glue", "sst2")`. |
| [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) | Stanford Sentiment Treebank, sentence-level positive/negative. |
| [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) | News headlines in four topics (World, Sports, Business, Sci/Tech). |
| [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) | Amazon product reviews, binary polarity. Larger than IMDB. |
| [rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad) | SQuAD 1.1 — Wikipedia paragraphs + extractive question/answer spans. |
| [rajpurkar/squad_v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | SQuAD 2.0 — same as 1.1 plus unanswerable questions. |
| [google/boolq](https://huggingface.co/datasets/google/boolq) | Yes/no questions with a Wikipedia passage. Reading-comprehension classification. |
| [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail) | News articles paired with bullet highlights. Standard summarization benchmark. |
| [EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum) | BBC articles with a one-sentence summary. Harder than CNN/DailyMail. |
| [wmt/wmt14](https://huggingface.co/datasets/wmt/wmt14) | WMT 2014 translation (e.g. English–German). Config names the language pair. |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Full Wikipedia dumps by language/date. Pretraining and retrieval corpus. |
| [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | WikiText-2 / WikiText-103 — clean Wikipedia language-modeling text. |
| [allenai/c4](https://huggingface.co/datasets/allenai/c4) | Colossal Clean Crawled Corpus. Web text used to pretrain T5; huge, stream it. |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | MMLU — multiple-choice questions across 57 academic subjects. LLM eval staple. |
| [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) | HellaSwag — pick the plausible continuation of a short scene. Commonsense eval. |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | Grade-school math word problems with step-by-step solutions. |
| [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | 52k instruction / input / output triples. Classic SFT starter set. |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 15k human-written instruction records (Databricks employees). Open license. |
| [mozilla-foundation/common_voice_17_0](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) | Crowdsourced speech: audio + transcript, many languages. ASR. |

`load_dataset("stanfordnlp/imdb")` is enough when there is one config. Multi-config sets need a second argument: `load_dataset("nyu-mll/glue", "mnli")`. Huge corpora (`c4`, Wikipedia) should use `streaming=True` so they are not fully downloaded.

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
