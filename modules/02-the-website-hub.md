# Module 2 — The website (Hub)

[Syllabus](../README.md) · Previous: [Module 1](01-what-huggingface-is.md) · Next: [Module 3 — Tokens and licenses](03-accounts-tokens-licenses.md)

---

## Goals

- Search models and datasets on the Hub
- Read a model card in a fixed order
- Use a Space and recognize it as a git repo

Do this in a browser. No code yet.

## 2.1 Search for a model

1. Open [https://huggingface.co/models](https://huggingface.co/models)
2. Use the left filters:
   - **Task:** Text Classification, Text Generation, Image Classification, …
   - **Libraries:** Transformers, Diffusers, …
   - **Language**
   - **Licenses**
3. Sort by **Downloads** or **Trending** only as a starting point — not as proof of quality.

Open a well-known example, e.g. [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased).

## 2.2 Read a model page (this is a skill)

On every model page, read in this order:

1. **Model card (README)** — intended use, limitations, training data, license
2. **Files and versions** — `safetensors` present? tokenizer files present?
3. **Use this model** widget — copy-paste snippets for `transformers`, `pipeline`, etc.
4. **Inference widget** (if shown) — type a sample, see output
5. **Discussions / Community** — known issues
6. **License** — can you use it commercially? must you share derivatives?

Red flags:

- No model card
- Only `.bin` weights and no `safetensors`
- Unclear license
- Claims that do not match the task tag
- Gated model you have not agreed to the terms for

## 2.3 Datasets on the website

1. Open [https://huggingface.co/datasets](https://huggingface.co/datasets)
2. Open a dataset, e.g. [imdb](https://huggingface.co/datasets/imdb) or [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)
3. Use the **Dataset Viewer** to scroll rows
4. Read the dataset card: splits (`train` / `test`), fields, license, how it was collected

## 2.4 Spaces

1. Open [https://huggingface.co/spaces](https://huggingface.co/spaces)
2. Open any Gradio demo and use it
3. Click **Files** — this is also a git repo (`app.py`, `requirements.txt`, `README.md`)
4. Click **Duplicate** later when you want your own copy ([Module 15](15-spaces-and-demos.md))

## 2.5 Organizations and collections

- **Organizations** group models (e.g. `google`, `meta-llama`, `openai`, `HuggingFaceH4`)
- **Collections** are curated lists on a profile
- **Papers** pages often link official checkpoints

## Checkpoint

- [ ] You opened one model, one dataset, one Space
- [ ] You can find license, files, and a usage snippet without guessing

---

Next: [Module 3 — Accounts, tokens, licenses](03-accounts-tokens-licenses.md)
