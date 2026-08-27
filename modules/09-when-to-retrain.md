# Module 9 — When to retrain (fine-tune)

[Syllabus](../README.md) · Previous: [Module 8](08-tokenizers.md) · Next: [Module 10 — Prepare data](10-prepare-training-data.md)

---

## Goals

- Explain fine-tune vs prompt vs RAG
- Pick a base model that matches task, size, and license

“Retrain” on the Hub almost always means **fine-tune**: start from pretrained weights, continue training on your data. Training from scratch is rare and expensive.

## Choose a strategy

| Situation | Prefer |
|-----------|--------|
| General knowledge, one-off answers | Prompt a strong instruct model |
| Need private/current documents | RAG (retrieve, then generate) |
| Stable labels, domain jargon, style, or format | Fine-tune |
| Tiny data (< few hundred rows) | Prompt / few-shot first; fine-tune only if it fails |
| Must run cheaply on-device | Distil / small model + fine-tune |

## Pick a base model

Match **task + size + license + tokenizer language**:

- Classification / NER: `distilbert-base-uncased`, `bert-base-multilingual-cased`, `roberta-base`, `deberta-v3-small`
- Seq2seq (summarize, translate): `google-t5/t5-small`, `facebook/bart-large-cnn`
- Small LLM SFT: `Qwen/Qwen2.5-0.5B-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`
- Larger LLM SFT (GPU): `Qwen/Qwen2.5-7B-Instruct`, Llama/Gemma if you accepted the gate

Start smaller than you think. A working DistilBERT beats a broken 7B.

## Checkpoint

- [ ] You can explain fine-tune vs prompt vs RAG
- [ ] You picked a candidate base model for a real task of yours

---

Next: [Module 10 — Prepare training data](10-prepare-training-data.md)
