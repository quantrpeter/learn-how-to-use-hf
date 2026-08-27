# Module 15 — Spaces (demo your model)

[Syllabus](../README.md) · Previous: [Module 14](14-evaluate-save-publish.md) · Next: [Module 16 — Production inference](16-production-inference.md)

---

## Goals

- Create a Gradio Space
- Point it at your Hub (or local) model
- Debug a failed Space build from logs

1. [https://huggingface.co/new-space](https://huggingface.co/new-space)
2. SDK: **Gradio**
3. Hardware: CPU is enough for DistilBERT

`app.py`:

```python
import gradio as gr
from transformers import pipeline

clf = pipeline("text-classification", model="<you>/imdb-distilbert")

def predict(text):
    out = clf(text)[0]
    return {out["label"]: float(out["score"])}

gr.Interface(fn=predict, inputs="text", outputs="label").launch()
```

`requirements.txt`:

```text
transformers
torch
gradio
safetensors
```

Push:

```bash
hf upload <you>/<space-name> . --repo-type space
```

Or use the web UI **Files** tab. Logs are on the Space page if the build fails (usually missing dependency or wrong model id).

Duplicate an existing Space first if you want a template.

## Checkpoint

- [ ] A public or private Space returns a prediction in the browser

---

Next: [Module 16 — Production inference](16-production-inference.md)
