# Module 1 — What Hugging Face is

[Syllabus](../README.md) · Previous: [Module 0](00-setup.md) · Next: [Module 2 — The website](02-the-website-hub.md)

---

## Goals

- Explain Hub vs libraries vs inference
- Name the main Hub objects and Python libraries
- Recognize the files inside a model repo

Hugging Face is three things you will use constantly:

1. **The Hub** — a git-backed website of models, datasets, and demo apps (Spaces)
2. **Libraries** — Python packages that load those artifacts and run training/inference
3. **Inference & compute** — hosted APIs, endpoints, and community GPUs (Spaces)

## Core Hub objects

| Object | URL pattern | What it is |
|--------|-------------|------------|
| Model | `huggingface.co/<user-or-org>/<model>` | Weights + config + tokenizer + model card |
| Dataset | `huggingface.co/datasets/<user-or-org>/<name>` | Data files + dataset card + viewer |
| Space | `huggingface.co/spaces/<user-or-org>/<name>` | A running demo (Gradio / Streamlit / Docker) |
| Paper | `huggingface.co/papers/...` | Paper + linked models/datasets |

## Core libraries (learn these names)

| Library | Job |
|---------|-----|
| `huggingface_hub` | Login, download, upload, Hub API |
| `transformers` | Pretrained NLP/vision/audio models + `Trainer` |
| `datasets` | Load and transform datasets efficiently |
| `tokenizers` | Fast tokenization (used under `transformers`) |
| `accelerate` | Multi-GPU / mixed precision without rewriting training |
| `peft` | LoRA and other parameter-efficient adapters |
| `trl` | LLM training (SFT, DPO, GRPO, …) |
| `evaluate` | Metrics |
| `diffusers` | Diffusion / image generation models |
| `gradio` | Quick UIs, often deployed as Spaces |

A Hub **model repo** is a git repository. Typical files:

```
config.json              # architecture + hyperparameters
model.safetensors        # weights (prefer this over .bin)
tokenizer.json           # tokenizer
tokenizer_config.json
special_tokens_map.json
generation_config.json   # optional, for generative models
README.md                # model card
```

## Checkpoint

- [ ] You can name Hub vs libraries vs inference
- [ ] You know a model repo is git + files, not a mystery blob

---

Next: [Module 2 — The website (Hub)](02-the-website-hub.md)
