# Module 4 — Hugging Face CLI

[Syllabus](../README.md) · Previous: [Module 3](03-accounts-tokens-licenses.md) · Next: [Module 5 — Hub in Python](05-huggingface-hub-python.md)

---

## Goals

- Log in and inspect identity from the terminal
- Download a model or dataset into cache or a local folder
- Create a repo and upload files
- Find and scan the Hub cache

The current CLI command is `hf` (package `huggingface_hub`). Older docs say `huggingface-cli`; many subcommands still work, but learn `hf`.

## 4.1 Help and identity

```bash
hf --help
hf auth whoami
hf auth logout          # only when you need to switch accounts
```

## 4.2 Download a model or dataset

```bash
# Entire model repo into the Hub cache (recommended)
hf download distilbert/distilbert-base-uncased

# Specific file
hf download distilbert/distilbert-base-uncased config.json

# Dataset
hf download stanfordnlp/imdb --repo-type dataset

# Local folder instead of cache
hf download distilbert/distilbert-base-uncased --local-dir ./models/distilbert
```

Cache location (Linux/macOS): `~/.cache/huggingface/hub/`

Inspect cache:

```bash
hf cache scan
hf cache delete --help
```

## 4.3 Upload

You need a **Write** token and a repo that exists (or create it first).

```bash
# Create a model repo on the Hub
hf repo create my-first-model --type model   # private: add --private

# Upload a folder
hf upload my-first-model ./my-local-folder
```

Repo id is `username/my-first-model` if you omit the namespace.

## 4.4 Git workflow (optional, still useful)

Hub repos are git repos with **Git LFS** for large files.

```bash
git lfs install
hf repo create my-first-model --type model
git clone https://huggingface.co/<you>/my-first-model
# copy files in, then:
git add .
git commit -m "Add weights"
git push
```

Prefer `safetensors` and `hf upload` unless you already live in git.

## 4.5 Useful extras

```bash
hf env                  # versions, cache, token presence
hf repo info distilbert/distilbert-base-uncased
```

## Checkpoint

- [ ] `hf download` pulled a small model
- [ ] You found the cache directory
- [ ] You understand download ≠ “installed like pip”

---

Next: [Module 5 — `huggingface_hub` in Python](05-huggingface-hub-python.md)
