"""Token lookup for the PC-side tools (never printed): env HF_TOKEN -> <repo>/.secrets/.hf_token.
Use a fine-grained Hugging Face token with write access to your own three repos (see kaggle/README.md)."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                  # kaggle/
PROJECT = HERE.parent                                        # repository root
CANDIDATES = [PROJECT / ".secrets" / ".hf_token"]


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for f in CANDIDATES:
        if f.is_file() and f.read_text().strip():
            return f.read_text().strip()
    raise SystemExit("no HF token: set HF_TOKEN or put one in " + " or ".join(map(str, CANDIDATES)))


def api_and_user():
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    return api, os.environ.get("HF_USER") or api.whoami()["name"]
