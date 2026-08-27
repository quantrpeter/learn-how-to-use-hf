# Module 13 — LLM supervised fine-tuning with TRL

[Syllabus](../README.md) · Previous: [Module 12](12-lora-qlora.md) · Next: [Module 14 — Publish](14-evaluate-save-publish.md)

---

## Goals

- Run `SFTTrainer` on a tiny chat dataset
- Save tokenizer + weights (or adapters)
- Know not to train on eval prompts

For chat/instruct models, use **TRL** `SFTTrainer` instead of hand-rolling a causal LM loop.

```bash
pip install -U trl
```

```python
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(model_id)

data = Dataset.from_list(
    [
        {
            "messages": [
                {"role": "user", "content": "Name one use of LoRA."},
                {"role": "assistant", "content": "Fine-tune a large model with few trainable parameters."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is the Hugging Face Hub?"},
                {"role": "assistant", "content": "A git-based host for models, datasets, and Spaces."},
            ]
        },
    ]
)

args = SFTConfig(
    output_dir="./checkpoints/sft-demo",
    max_length=512,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    learning_rate=2e-5,
    logging_steps=1,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=data,
    processing_class=tok,
)
trainer.train()
trainer.save_model("./models/sft-demo")
tok.save_pretrained("./models/sft-demo")
```

Replace the toy `Dataset` with your real chat data ([Module 10](10-prepare-training-data.md)). Combine with LoRA from [Module 12](12-lora-qlora.md) for 7B-class models.

**Do not** train on eval prompts you will later claim as “zero-shot” scores.

## Checkpoint

- [ ] Toy SFT ran (even 2–3 samples is enough to learn the API)
- [ ] Saved folder contains adapter or full weights + tokenizer

---

Next: [Module 14 — Evaluate, save, publish](14-evaluate-save-publish.md)
