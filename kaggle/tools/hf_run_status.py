"""Status, epoch, speed and test Dice of every run, read from the HF state repo (no Kaggle needed).
    python3 tools/hf_run_status.py              all runs
    python3 tools/hf_run_status.py B_q L0_      runs whose id starts with these prefixes
"""
import json
import sys
import time

from huggingface_hub import snapshot_download

from _tok import HERE, api_and_user

api, user = api_and_user()
tmp = HERE / ".tmp_status"
snapshot_download(f"{user}/qtl-revision-state", repo_type="dataset", token=api.token, local_dir=str(tmp),
                  allow_patterns=["runs/*/status.json"])
prefixes = sys.argv[1:]
print("now (UTC):", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
counts = {}
for d in sorted((tmp / "runs").glob("*")):
    if prefixes and not any(d.name.startswith(p) for p in prefixes):
        continue
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    counts[st.get("status", "?")] = counts.get(st.get("status", "?"), 0) + 1
    age = (time.time() - st["heartbeat"]) / 60 if st.get("heartbeat") else None
    tv = st.get("test_vol_dice")
    print(f"{d.name:45s} {st.get('status', '?'):8s} ep {st.get('epoch', '-')!s:>3}/{st.get('epochs', '-')!s:<3} "
          f"test vol-Dice {tv if tv is None else f'{tv:.4f}'!s:8s} {st.get('sec_per_epoch', '')!s:>6}s/ep "
          f"{f'heartbeat {age:.0f} min ago' if age is not None and st.get('status') == 'running' else ''}")
print(counts)
