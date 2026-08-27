# Appendix A — Common errors

[Syllabus](../README.md) · [Module 17](17-skills-checklist.md) · [Appendix B](appendix-b-official-docs.md)

---

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `401` / `403` | No token, wrong token, gated model | `hf auth whoami`; accept gate on website |
| `safetensors` missing / pickle warning | Old `.bin` only | Prefer another checkpoint or convert |
| CUDA OOM | Batch too big | Smaller batch, shorter `max_length`, LoRA/4-bit |
| Garbage LLM output | Forgot chat template | `apply_chat_template` |
| Tokenizer mismatch | Different tokenizer than weights | Load tokenizer from the same `model_id` |
| `pad_token` is `None` | Many decoder-only models | `tok.pad_token = tok.eos_token` |
| Train loss NaN | LR too high, bad labels, mixed lengths | Lower LR, check labels, clip grad |
| Space build fail | Missing `requirements.txt` dep | Read Space logs, pin versions |
