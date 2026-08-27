# Module 12 — LoRA / QLoRA (retrain large models cheaply)

[Syllabus](../README.md) · Previous: [Module 11](11-fine-tune-with-trainer.md) · Next: [Module 13 — TRL SFT](13-llm-sft-with-trl.md)

---

## Goals

- Explain LoRA vs full fine-tune vs QLoRA
- Wrap a model with PEFT adapters
- Save, reload, and optionally merge adapters

Full fine-tuning updates every weight. **LoRA** freezes the base model and trains small adapter matrices. **QLoRA** loads the base in 4-bit and trains LoRA on top.

Use this for LLMs and anything that does not fit in VRAM.

```bash
pip install -U peft
# GPU only:
pip install -U bitsandbytes
```

## 12.1 LoRA on a classifier (pattern)

```python
from peft import LoraConfig, get_peft_model, TaskType

lora = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_lin", "v_lin"],  # names depend on architecture
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
# then pass `model` into Trainer as usual
```

After training, save adapters:

```python
model.save_pretrained("./models/imdb-lora")
tok.save_pretrained("./models/imdb-lora")
```

Load later:

```python
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer

model = AutoPeftModelForSequenceClassification.from_pretrained("./models/imdb-lora")
tok = AutoTokenizer.from_pretrained("./models/imdb-lora")
# optional: merge into base weights for a single checkpoint
merged = model.merge_and_unload()
merged.save_pretrained("./models/imdb-lora-merged")
```

## 12.2 QLoRA sketch (causal LM, GPU)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    base,
    quantization_config=bnb,
    device_map="auto",
)
model = get_peft_model(
    model,
    LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
    ),
)
```

`target_modules` must match layer names (`q_proj`, `v_proj`, …). If unsure, print `model.named_modules()` or use `"all-linear"` on recent PEFT.

## Checkpoint

- [ ] You know LoRA trains adapters, not the full net
- [ ] You know QLoRA needs GPU + bitsandbytes

---

Next: [Module 13 — LLM SFT with TRL](13-llm-sft-with-trl.md)
