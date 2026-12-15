#!/usr/bin/env python3
"""Download BraTS 2020 from Kaggle, then build the training cache.

One command, but it needs a Kaggle API token — Kaggle does not allow anonymous
dataset downloads, so this step cannot be automated away.

    make data
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from qtl.config import DATA_RAW, ROOT
from qtl.utils import log, setup_logging

DATASET = "awsaf49/brats2020-training-data"
TOKEN = Path.home() / ".kaggle" / "kaggle.json"
ACCESS_TOKEN = Path.home() / ".kaggle" / "access_token"
DOTENV = ROOT / ".env"

INSTRUCTIONS = f"""
╭──────────────────────────────────────────────────────────────────────────╮
│  KAGGLE CREDENTIALS REQUIRED — this is the one step I cannot do for you  │
╰──────────────────────────────────────────────────────────────────────────╯

Kaggle blocks anonymous dataset downloads. Two minutes of setup:

  1. Go to  https://www.kaggle.com/settings/account
  2. Scroll to "API" and click  [ Create New Token ]
     -> your browser downloads kaggle.json
  3. Install it:

       mkdir -p ~/.kaggle
       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
       chmod 600 ~/.kaggle/kaggle.json

  4. Accept the dataset's terms once, while signed in:
       https://www.kaggle.com/datasets/{DATASET}

  5. Re-run:   make data

Alternatively, put a newer-style API token in this project's .env (it is
gitignored, and never printed):
       KAGGLE_API_KEY=KGAT_xxxxxxxxxxxxxxxx

...or export classic credentials:
       export KAGGLE_USERNAME=your_username
       export KAGGLE_KEY=your_api_key

No token yet? You can still exercise the whole pipeline on synthetic data:
       ./.venv/bin/python scripts/preprocess.py --synthetic
"""


def _install_token_from_dotenv() -> bool:
    """Accept a newer-style `KGAT_...` token from .env and place it where the
    Kaggle CLI looks for it. The token is never logged."""
    if not DOTENV.exists():
        return False
    for line in DOTENV.read_text().splitlines():
        line = line.strip()
        if not line.startswith("KAGGLE_API_KEY="):
            continue
        tok = line.split("=", 1)[1].strip().strip('"\'')
        if not tok:
            return False
        ACCESS_TOKEN.parent.mkdir(parents=True, exist_ok=True)
        ACCESS_TOKEN.write_text(tok)
        ACCESS_TOKEN.chmod(0o600)
        log.info(f"installed API token from .env -> {ACCESS_TOKEN} (not logged)")
        return True
    return False


def have_credentials() -> bool:
    if TOKEN.exists() or ACCESS_TOKEN.exists():
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return _install_token_from_dotenv()


def main() -> int:
    setup_logging()

    if not have_credentials():
        print(INSTRUCTIONS)
        return 1

    if TOKEN.exists() and (TOKEN.stat().st_mode & 0o077):
        log.warning(f"tightening permissions on {TOKEN} (Kaggle refuses world-readable tokens)")
        TOKEN.chmod(0o600)

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    existing = list(DATA_RAW.rglob("*.h5"))
    if existing:
        log.info(f"{len(existing)} .h5 files already present — skipping download")
    else:
        log.info(f"downloading {DATASET} -> {DATA_RAW} (this is several GB)")
        kaggle = ROOT / ".venv" / "bin" / "kaggle"
        r = subprocess.run(
            [str(kaggle), "datasets", "download", "-d", DATASET, "-p", str(DATA_RAW)],
            capture_output=False,
        )
        if r.returncode != 0:
            log.error("kaggle download failed — check the token, and that you have "
                      f"accepted the dataset terms at kaggle.com/datasets/{DATASET}")
            return r.returncode

        for z in DATA_RAW.glob("*.zip"):
            log.info(f"extracting {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(DATA_RAW)
            z.unlink()
        log.info(f"extracted {len(list(DATA_RAW.rglob('*.h5')))} .h5 files")

    log.info("building the training cache")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preprocess.py")]
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
