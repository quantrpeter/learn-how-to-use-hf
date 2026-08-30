# Module 6 — Inference with Transformers

[Syllabus](../README.md) · Previous: [Module 5](05-huggingface-hub-python.md) · Next: [Module 7 — Datasets](07-datasets.md)

---

## Goals

- Run a `pipeline` for a Hub task
- Load tokenizer + model with `Auto*`
- Choose CPU vs CUDA and dtype
- Generate text with a chat template

This is the default way to **use** a model on your machine.

## 6.1 The `pipeline` (start here)

!!! [transformers library](https://github.com/huggingface/transformers) is from huggingface

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)
print(classifier("I love this course."))
print(classifier(["great movie", "terrible acting"]))
```

GPT-style **completion** (`text-generation` — decoder-only). The model continues the prompt:

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="openai-community/gpt2",
)
print(generator("Hugging Face makes it easy to", max_new_tokens=32))
```

T5-style **text-to-text** (`text2text-generation` — encoder-decoder). Prefix the input with the task:

```python
from transformers import pipeline

t2t = pipeline(
    "text2text-generation",
    model="google-t5/t5-small",
)
print(t2t("translate English to German: Hugging Face is a community."))
print(t2t("summarize: Pipelines wrap tokenizer, model, and post-processing into one call."))
```

Dedicated **summarization** (BART / T5 fine-tuned for that task — long → short):

```python
from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
)
article = (
    "Hugging Face hosts models, datasets, and Spaces. "
    "The transformers library loads a checkpoint and runs inference with a pipeline. "
    "You can also load the tokenizer and model yourself when you need more control."
)
print(summarizer(article, max_length=40, min_length=15, do_sample=False))
```

`text-generation` appends tokens. `text2text-generation` rewrites the whole input. `summarization` is a specialized text2text task with length controls.

Common pipeline tasks (three public checkpoints each — Hub download order changes; not a quality ranking):

| Task string | Typical use | Example models |
|-------------|-------------|----------------|
| text-classification / sentiment-analysis | Labels | [distilbert/distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)<br>[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)<br>[cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) |
| token-classification | NER | [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER)<br>[dbmdz/bert-large-cased-finetuned-conll03-english](https://huggingface.co/dbmdz/bert-large-cased-finetuned-conll03-english)<br>[dslim/distilbert-NER](https://huggingface.co/dslim/distilbert-NER) |
| question-answering | Extractive QA | [deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2)<br>[distilbert/distilbert-base-cased-distilled-squad](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad)<br>[deepset/tinyroberta-squad2](https://huggingface.co/deepset/tinyroberta-squad2) |
| text-generation | GPT-style completion | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)<br>[Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)<br>[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| text2text-generation | T5 / BART | [google-t5/t5-small](https://huggingface.co/google-t5/t5-small)<br>[google-t5/t5-base](https://huggingface.co/google-t5/t5-base)<br>[google/flan-t5-base](https://huggingface.co/google/flan-t5-base) |
| summarization | Long → short | [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn)<br>[sshleifer/distilbart-cnn-12-6](https://huggingface.co/sshleifer/distilbart-cnn-12-6)<br>[google/pegasus-xsum](https://huggingface.co/google/pegasus-xsum) |
| translation | Language pair | [Helsinki-NLP/opus-mt-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr)<br>[Helsinki-NLP/opus-mt-en-de](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)<br>[facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) |
| fill-mask | BERT-style | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)<br>[FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base)<br>[FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) |
| feature-extraction | Embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)<br>[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)<br>[BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) |
| image-classification | Vision | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)<br>[microsoft/resnet-50](https://huggingface.co/microsoft/resnet-50)<br>[facebook/deit-base-distilled-patch16-224](https://huggingface.co/facebook/deit-base-distilled-patch16-224) |
| automatic-speech-recognition | Whisper etc. | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny)<br>[openai/whisper-small](https://huggingface.co/openai/whisper-small)<br>[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) |

The Hub model page’s **task** tag should match the pipeline you pick. Swap `model=` in the snippets above to try another checkpoint.

## 6.2 Load model + tokenizer yourself

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_id = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

inputs = tokenizer("I love this course.", return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
pred = logits.argmax(dim=-1).item()
print(model.config.id2label[pred], logits.softmax(dim=-1))
```

You already ran the model with `pipeline` in 6.1. You still need `Auto*` because **`pipeline` is a wrapper around `Auto*`**, not a replacement.

`pipeline("sentiment-analysis", model=...)` does three jobs for you: load tokenizer + model (`AutoTokenizer` + `AutoModelForSequenceClassification`), run the forward pass, and turn logits into `[{label, score}]`. That is the right default for “give me an answer.”

Drop down to `Auto*` when the wrapper is in the way:

- You need **raw tensors** (logits, hidden states, token probabilities) — training, custom thresholds, calibration
- You want a **different decode path** than the pipeline’s (chat template in 6.4, beam search, constrained decoding)
- You will **fine-tune** later ([Module 11](11-fine-tune-with-trainer.md)) — `Trainer` takes a model + tokenizer, not a pipeline
- You need to **inspect or change** `config` before the forward pass

*** Rule: start with `pipeline`. Switch to `Auto*` when you must touch tensors, config, or training. `pipeline` still calls `Auto*` internally — you are just doing those steps yourself. ***

`Auto*` is a **factory**, not a model. `from_pretrained(model_id)` downloads the repo (or reads the cache), opens `config.json`, and constructs the matching tokenizer / architecture. You write `AutoModelForSequenceClassification` once; Hugging Face maps `model_type` to `DistilBertForSequenceClassification`, `RobertaForSequenceClassification`, and so on. Prefer `Auto*` over importing a concrete class by hand — the same snippet works when you swap the Hub id.

The head in the name must match the task:

| Class | Use when |
|-------|----------|
| `AutoTokenizer` | Always — encode / decode text |
| `AutoConfig` | Read `config.json` without loading weights |
| `AutoModel` | Bare backbone (hidden states, embeddings) |
| `AutoModelForSequenceClassification` | Labels (sentiment, topic) |
| `AutoModelForCausalLM` | GPT-style generation |
| `AutoModelForSeq2SeqLM` | T5 / BART text2text |

`config.json` is the checkpoint’s architecture card. Typical keys:

| Key | Meaning |
|-----|---------|
| `model_type` | Architecture family (`distilbert`, `bert`, `qwen2`, `t5`, …) — this is what `Auto*` looks up |
| `architectures` | Concrete class name saved at train time |
| `vocab_size` | Tokenizer vocabulary size |
| `hidden_size` / `num_hidden_layers` / `num_attention_heads` | Width and depth |
| `max_position_embeddings` | Context length the model was built for |
| `num_labels` | How many classes the classification head has |
| `id2label` / `label2id` | Map class index ↔ name (`0` → `NEGATIVE`) |
| `torch_dtype` | How the weights were stored (see 6.3) |

Weights live in `model.safetensors` (or sharded `*.safetensors`). Tokenizer files (`tokenizer.json`, `vocab.txt`, …) are separate — `AutoTokenizer` loads those, not `config.json`.

## 6.3 Device and dtype

```python
import torch
from transformers import pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    device=device,
    torch_dtype=dtype,
)
print(pipe("Explain tokenization in one sentence.", max_new_tokens=64))
```

**dtype** (data type) is the numeric format of each weight and activation. It is not the device. Device is *where* tensors live (`cpu` / `cuda`); dtype is *how many bits* each number uses.

| dtype | Bits | Typical use |
|-------|------|-------------|
| `torch.float32` (`fp32`) | 32 | Default on CPU. Safest, largest memory. |
| `torch.float16` (`fp16`) | 16 | NVIDIA GPUs. ~2× less VRAM, faster matmuls. Can overflow on some ops. |
| `torch.bfloat16` (`bf16`) | 16 | Ampere+ GPUs / recent CPUs. Same range as fp32, less precision. Often the better 16-bit default. |
| `torch.int8` / 4-bit | 8 / 4 | Quantization ([Module 12](12-lora-qlora.md)) — extra setup, not a `torch_dtype=` swap. |

`pipeline(..., torch_dtype=dtype)` casts the loaded weights. A 0.5B model in fp16 is roughly half the RAM of fp32. CPU usually stays on `float32` (fp16 math is slow or missing). CUDA can use `float16` or `bfloat16`.

Notes:

- CPU works for DistilBERT-sized models
- 7B LLMs want a GPU, or quantization ([Module 12](12-lora-qlora.md))
- First run downloads weights into the Hub cache

## 6.4 Generation parameters (LLMs)

```python
pipe(
    "Write a haiku about GPUs.",
    max_new_tokens=80,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
)
```

| Parameter | Effect |
|-----------|--------|
| `max_new_tokens` | Length cap |
| `temperature` | Higher = more random |
| `top_p` | Nucleus sampling |
| `do_sample=False` | Greedy / beam (more deterministic) |

For chat models, use the **chat template**:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

messages = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "What is LoRA?"},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=128)
print(tok.decode(out[0], skip_special_tokens=True))
```

Always use `apply_chat_template` for instruct/chat checkpoints. Raw `pipeline("text-generation")` without the template often degrades quality.

## Checkpoint

- [ ] Sentiment pipeline runs
- [ ] You loaded tokenizer + model with `Auto*`
- [ ] You know CPU vs CUDA

---

Next: [Module 7 — Datasets](07-datasets.md)
