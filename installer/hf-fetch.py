"""Downloads one file from a Hugging Face repo at a pinned revision. Resumable: huggingface_hub keeps the partial
file under <local-dir>\\.cache and continues it on the next run. Used by install.ps1.

    python -I hf-fetch.py <repo> <filename> <revision> <local-dir>
"""
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import hf_hub_download  # noqa: E402

repo, filename, revision, local_dir = sys.argv[1:5]
path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=local_dir)
print("downloaded:", path)
