# Module 5 — `huggingface_hub` in Python

[Syllabus](../README.md) · Previous: [Module 4](04-huggingface-cli.md) · Next: [Module 6 — Inference](06-inference-with-transformers.md)

---

## Goals

- Log in and identify yourself from Python
- Download one file or a whole repo
- Create a Hub repo and upload a folder

`transformers` and `datasets` call this library for you. You only need it directly for Hub admin tasks.

```python
from huggingface_hub import login, whoami, hf_hub_download, snapshot_download, HfApi

login()  # uses cached token, or pass token="hf_..."
print(whoami())

# One file
path = hf_hub_download(
    repo_id="distilbert/distilbert-base-uncased",
    filename="config.json",
)

# Whole repo
local_dir = snapshot_download("distilbert/distilbert-base-uncased")
print(f'local_dir=${local_dir}')

#api = HfApi()
#api.create_repo("my-first-model", exist_ok=True, private=True)
#api.upload_folder(folder_path="./my-local-folder", repo_id="<you>/my-first-model")
```

<img width="2084" height="147" alt="image" src="https://github.com/user-attachments/assets/32067fe9-a93f-4c33-bd56-5ce124dcc7ad" />


## Checkpoint

- [ ] You downloaded `config.json` from Python
- [ ] You can create a repo without the website

---

Next: [Module 6 — Inference with Transformers](06-inference-with-transformers.md)
