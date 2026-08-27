# Module 0 — Setup

[Syllabus](../README.md) · Next: [Module 1 — What Hugging Face is](01-what-huggingface-is.md)

---

## Goals

- Python environment ready
- Hugging Face account created
- Access token stored (never committed to git)

## 0.1 Create an account

1. Open [https://huggingface.co/join](https://huggingface.co/join)
2. Verify email
3. Open your profile: `https://huggingface.co/<your-username>`

## 0.2 Create an access token

1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. **Create new token**
3. Start with **Read** for downloading public models
4. Create a second **Write** token later when you upload models (keep scopes minimal)
5. Copy the token once. You will not see it again.

Treat the token like a password. Do not paste it into notebooks you will share.

## 0.3 Install Python packages

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -U pip
pip install -U "huggingface_hub[cli]" transformers datasets accelerate evaluate
```

Optional later:

```bash
pip install -U peft bitsandbytes trl gradio
```

`bitsandbytes` needs a CUDA GPU. Skip it on CPU-only machines.

## 0.4 Log in

```bash
hf auth login
```

Paste the token when prompted. This writes to `~/.cache/huggingface/token` (or the Hub credential store). Confirm:

```bash
hf auth whoami
```

You should see your username.

## Checkpoint

- [ ] `hf auth whoami` prints your username
- [ ] You did **not** put the token in a git-tracked file

---

Next: [Module 1 — What Hugging Face is](01-what-huggingface-is.md)
