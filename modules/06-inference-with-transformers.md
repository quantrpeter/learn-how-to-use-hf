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
generator = pipeline(
    "text-generation",
    model="openai-community/gpt2",
)
print(generator("Hugging Face makes it easy to", max_new_tokens=32))
```

T5-style **text-to-text** (`text2text-generation` — encoder-decoder). Prefix the input with the task:

```python
t2t = pipeline(
    "text2text-generation",
    model="google-t5/t5-small",
)
print(t2t("translate English to German: Hugging Face is a community."))
print(t2t("summarize: Pipelines wrap tokenizer, model, and post-processing into one call."))
```

Dedicated **summarization** (BART / T5 fine-tuned for that task — long → short):

```python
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

Common pipeline tasks:

| Task string | Typical use |
|-------------|-------------|
| `text-classification` / `sentiment-analysis` | Labels |
| `token-classification` | NER |
| `question-answering` | Extractive QA |
| `text-generation` | GPT-style completion |
| `text2text-generation` | T5 / BART |
| `summarization` | Long → short |
| `translation` | Language pair |
| `fill-mask` | BERT-style |
| `feature-extraction` | Embeddings |
| `image-classification` | Vision |
| `automatic-speech-recognition` | Whisper etc. |

The Hub model page’s **task** tag should match the pipeline you pick.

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

`Auto*` classes read `config.json` and pick the right architecture. Prefer them over importing `DistilBertForSequenceClassification` by hand.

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
