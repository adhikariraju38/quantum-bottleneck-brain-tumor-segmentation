"""Inspect or seed the private HF repos from this PC (token: see tools/_tok.py; never printed).
    python3 tools/hf_state.py list         what is in the state / weights / data repos
    python3 tools/hf_state.py push-code    upload QTL_Revision_code.zip (build it first: tools/make_code_zip.py)
    python3 tools/hf_state.py pull         download the small state (runs, results, splits) into kaggle/state/
    python3 tools/hf_state.py clean-smoke  delete SMOKE_* leftovers from the state and weights repos
"""
import collections
import sys

from _tok import HERE, api_and_user

api, user = api_and_user()
state, weights, data = f"{user}/qtl-revision-state", f"{user}/qtl-revision-weights", f"{user}/qtl-revision-data"
cmd = sys.argv[1] if len(sys.argv) > 1 else "list"

if cmd == "list":
    for repo, kind in ((state, "dataset"), (weights, "model"), (data, "dataset")):
        try:
            info = api.repo_info(repo, repo_type=kind)
            files = api.list_repo_files(repo, repo_type=kind)
            print(f"{repo} ({kind}) private={info.private} files={len(files)}")
            print("  ", dict(collections.Counter(f.split("/")[0] for f in files)))
        except Exception as e:
            print(f"{repo}: not available ({type(e).__name__})")
elif cmd == "push-code":
    z = HERE / "QTL_Revision_code.zip"
    if not z.is_file():
        sys.exit("build it first: python3 tools/make_code_zip.py")
    api.create_repo(state, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(z), path_in_repo=f"code/{z.name}", repo_id=state, repo_type="dataset",
                    commit_message="code zip from PC")
    print("uploaded", z.name, "to", state, "(private)")
elif cmd == "pull":
    from huggingface_hub import snapshot_download
    dst = HERE / "state"
    snapshot_download(state, repo_type="dataset", token=api.token, local_dir=str(dst),
                      allow_patterns=["runs/*", "results/*", "splits/*"])
    print("state in", dst, "| analyse locally with: SE_ROOT=", dst, "(see README section 4)")
elif cmd == "clean-smoke":
    for repo, kind in ((state, "dataset"), (weights, "model")):
        try:
            files = api.list_repo_files(repo, repo_type=kind)
        except Exception:
            continue
        dirs = sorted({"/".join(f.split("/")[:2]) for f in files if "SMOKE_" in f})
        for d in dirs:
            api.delete_folder(d, repo_id=repo, repo_type=kind, commit_message="remove smoke leftovers")
        print(f"{repo}: removed {len(dirs)} smoke folder(s)")
else:
    sys.exit(__doc__)
