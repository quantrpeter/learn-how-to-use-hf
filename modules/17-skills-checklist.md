# Module 17 — Skills checklist and habits

[Syllabus](../README.md) · Previous: [Module 16](16-production-inference.md) · Appendices: [A](appendix-a-common-errors.md) · [B](appendix-b-official-docs.md)

---

## Goals

- Repeat the everyday Hub → train → publish loop
- Pin versions and dataset revisions
- Treat licenses, PII, and model cards as required skills

## Everyday workflow

1. Find a model/dataset on the Hub → read card + license + files
2. `pipeline` / notebook smoke test
3. Prepare train/eval data in `datasets`
4. Fine-tune with `Trainer` or `SFTTrainer` (+ LoRA if large)
5. Evaluate on held-out data and by reading outputs
6. `save_pretrained` + model card + `hf upload`
7. Optional Space

## Reproducibility

- Pin versions: `pip freeze > requirements.txt`
- Log `seed`, git commit, `model_id`, dataset revision (`load_dataset(..., revision="...")`)
- Prefer dataset **revisions** (git SHAs) over floating `main`

## Safety and ethics (non-optional skill)

- Do not train on data you are not allowed to use
- Do not publish models that memorize personal data
- State limitations on the model card
- Gated/base licenses still apply to your fine-tune
- For open-ended LLMs, test for obvious harmful completions before a public Space

## Commands worth muscle memory

```bash
hf auth login
hf auth whoami
hf download <repo>
hf upload <repo> <folder>
hf cache scan
```

```python
pipeline(...)
AutoTokenizer.from_pretrained(...)
AutoModelFor*.from_pretrained(...)
load_dataset(...)
Trainer.train() / SFTTrainer.train()
push_to_hub()
```

## What to learn next (after this syllabus)

- `accelerate launch` for multi-GPU
- DPO / preference tuning in TRL
- `diffusers` fine-tuning if you work with images
- Token classification / seq2seq `Trainer` (same pattern as [Module 11](11-fine-tune-with-trainer.md), different `AutoModelFor*`)
- Dataset streaming (`load_dataset(..., streaming=True)`) for data that does not fit on disk

## Checkpoint

- [ ] You can walk the everyday workflow without looking it up
- [ ] You know where licenses and eval splits fit in that loop

---

Appendices: [A — Common errors](appendix-a-common-errors.md) · [B — Official docs](appendix-b-official-docs.md)
