# Module 16 — Production inference (overview)

[Syllabus](../README.md) · Previous: [Module 15](15-spaces-and-demos.md) · Next: [Module 17 — Skills checklist](17-skills-checklist.md)

---

## Goals

- Choose local vs hosted vs Space
- Call Inference Providers from Python
- Know when to use TGI / vLLM instead of `pipeline`

| Option | When |
|--------|------|
| Local `pipeline` / `vLLM` / `TGI` | You own the GPU |
| [Inference Providers](https://huggingface.co/docs/inference-providers) on the model page | Quick HTTP calls, no server |
| Inference Endpoints | Dedicated hosted GPU, autoscaling |
| Spaces | Demos, light traffic, prototypes |

HTTP sketch (Providers / router; check current docs for the exact URL):

```python
from huggingface_hub import InferenceClient

client = InferenceClient(model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(client.text_classification("this is excellent"))
```

For serious LLM serving, look up **Text Generation Inference (TGI)** or **vLLM** rather than `pipeline` in a `for` loop.

## Checkpoint

- [ ] You know local vs hosted vs Space
- [ ] You ran one hosted call **or** decided to stay local

---

Next: [Module 17 — Skills checklist](17-skills-checklist.md)
