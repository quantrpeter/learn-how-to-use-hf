![](/image1.png)

# Learn Hugging Face

A practical course for the Hugging Face website, CLI, Python libraries, and model retraining (fine-tuning). Work through modules in order. Each module has goals, steps, and a checkpoint.

**Prerequisites:** Python 3.10+, basic terminal use, a Hugging Face account. A GPU is helpful from Module 11 onward but not required for small models.

**Suggested pace:** Modules 0–8 in 1–2 days. Modules 9–14 in 2–4 days (core “retrain a model” path). Modules 15–17 as needed.

Author : Hong Kong Programming Society

## Syllabus

| Module | Topic | You will be able to |
|--------|--------|---------------------|
| [0](modules/00-setup.md) | Setup | Install tools, create an account, store a token safely |
| [1](modules/01-what-huggingface-is.md) | What Hugging Face is | Explain Hub, models, datasets, Spaces, and the main libraries |
| [2](modules/02-the-website-hub.md) | The website (Hub) | Search models/datasets, read a model card, run Inference, fork a Space |
| [3](modules/03-accounts-tokens-licenses.md) | Accounts, tokens, permissions | Create tokens, use gated models, understand licenses |
| [4](modules/04-huggingface-cli.md) | Hugging Face CLI | Log in, download, upload, cache, and inspect repos from the terminal |
| [5](modules/05-huggingface-hub-python.md) | `huggingface_hub` in Python | Do the same Hub operations from code |
| [6](modules/06-inference-with-transformers.md) | Inference with Transformers | Run `pipeline()`, load a model locally, choose device (CPU/GPU) |
| [7](modules/07-datasets.md) | Datasets | Load, inspect, map, filter, and save datasets |
| [8](modules/08-tokenizers.md) | Tokenizers | Encode/decode text, understand special tokens and padding |
| [9](modules/09-when-to-retrain.md) | When to retrain | Decide fine-tune vs prompt vs RAG; pick a base model |
| [10](modules/10-prepare-training-data.md) | Prepare training data | Format classification and instruction datasets |
| [11](modules/11-fine-tune-with-trainer.md) | Fine-tune with Trainer | Retrain a small classifier end to end |
| [12](modules/12-lora-qlora.md) | Parameter-efficient fine-tuning | LoRA / QLoRA for larger models |
| [13](modules/13-llm-sft-with-trl.md) | LLM fine-tuning with TRL | Supervised fine-tuning (SFT) of a chat model |
| [14](modules/14-evaluate-save-publish.md) | Evaluate, save, publish | Metrics, checkpoints, model cards, `push_to_hub` |
| [15](modules/15-spaces-and-demos.md) | Spaces and demos | Put a model behind a Gradio app on Spaces |
| [16](modules/16-production-inference.md) | Production inference | Inference Providers, local serving, hardware notes |
| [17](modules/17-skills-checklist.md) | Skills checklist | Ethics, licenses, reproducibility, next steps |

## Appendices

- [A — Common errors](modules/appendix-a-common-errors.md)
- [B — Official docs](modules/appendix-b-official-docs.md)

## How to use this course

1. Finish [Module 0](modules/00-setup.md) today.
2. Do [Modules 2–4](modules/02-the-website-hub.md) in the browser and terminal (no training yet).
3. Run [Modules 6–8](modules/06-inference-with-transformers.md) in a notebook.
4. Complete [Module 11](modules/11-fine-tune-with-trainer.md) on IMDB (or your own CSV) — that is the first real retrain.
5. Only then attempt LoRA / SFT.
