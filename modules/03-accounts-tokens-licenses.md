# Module 3 — Accounts, tokens, gated models, licenses

[Syllabus](../README.md) · Previous: [Module 2](02-the-website-hub.md) · Next: [Module 4 — CLI](04-huggingface-cli.md)

---

## Goals

- Choose Read vs Write vs fine-grained tokens
- Get access to a gated model
- Check a license before fine-tuning or publishing

## 3.1 Token types

| Need | Token permission |
|------|------------------|
| Download public models | Read (or no token) |
| Download gated models you were granted | Read, plus you accepted the gate |
| `push_to_hub`, create repos | Write |
| Org-wide automation | Fine-grained token with repo-level scope |

Fine-grained tokens are preferred for anything that can write.

Create tokens at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

## 3.2 Gated models

Some models (Llama, Gemma, many commercial checkpoints) are **gated**:

1. Open the model page
2. Fill in the access form / accept license
3. Wait until status is **Granted**
4. Then `hf auth login` with a token from **that same account**

If download fails with `401` / `403`, you are not logged in, or not granted, or using the wrong account.

## 3.3 Licenses you will actually see

Read the license **before** fine-tuning or publishing a derivative:

- **Apache-2.0 / MIT** — usually easy to use and publish
- **OpenRAIL** — use restrictions (no harm, no certain domains)
- **Llama / Gemma community licenses** — extra conditions, often no trademark use
- **CC-BY-NC** — non-commercial data or weights

Fine-tuning does **not** erase the base license. Your new model usually inherits constraints.

## 3.4 Environment variable alternative to CLI login

```bash
export HF_TOKEN="hf_..."   # or HUGGING_FACE_HUB_TOKEN
```

Useful in CI. Still never commit this.

## Checkpoint

- [ ] You know Read vs Write
- [ ] You know what a gated model requires
- [ ] You will check license before publishing a fine-tune

---

Next: [Module 4 — Hugging Face CLI](04-huggingface-cli.md)
