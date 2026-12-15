"""Carry the SMALL state between sessions/platforms through the private HF dataset repo <user>/qtl-revision-state.
(Adapted from DoodleCraft dc/sync.py.) Checkpoints are NOT here: they go to the weights repo (qk.ckpt).

    sync.push()            changed small files (splits, results, run logs, metrics)
    sync.push(code=True)   also uploads the code zip so another platform can bootstrap itself
    sync.pull()            bring the state into this platform's P.root

HF allows ~1,000 API requests per 5 minutes: files are committed in batches of 150 in one commit each, and
only files this session created or changed are pushed (an unchanged pulled file is never pushed back, so a newer
copy from another machine is not overwritten). Two machines must not write the same run/experiment at once
(RunLock in qk.ckpt enforces this for training).
"""
import fnmatch
import json
import re
import time
from pathlib import Path

from . import env
from .env import P

ESSENTIAL = ["splits/*", "results/*", "runs/*", "metrics/*", "queue/*"]
STATE_QUICK = ESSENTIAL
IGNORE = ["*.tmp", "*LOCK.json", "*__pycache__*", "*.pyc", "*.pt"]
_warned = {"push": False}


def _api():
    from huggingface_hub import HfApi
    tok = env.hf_token(prompt=True)
    if not tok:
        raise RuntimeError("a Hugging Face WRITE token is needed (Kaggle: Add-ons > Secrets > HF_TOKEN)")
    api = HfApi(token=tok)
    return api, f"{env.hf_user(api)}/{env.STATE_REPO}"


def repo_id():
    return _api()[1]


def retry(fn, what="request", tries=6):
    """Run fn(); on HTTP 429 / transient network errors wait and try again."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            resp = getattr(e, "response", None)
            code = getattr(resp, "status_code", None)
            transient = code in (409, 412, 429, 500, 502, 503, 504) or "429" in str(e)[:200] or "timed out" in str(e).lower() \
                or type(e).__name__ in ("ConnectionError", "ReadTimeout", "ChunkedEncodingError")
            if not transient:
                raise
            m = re.search(r"[Rr]etry after (\d+) second", str(e))
            wait = min(int(m.group(1)) + 5 if m else 20 * (i + 1), 150)
            print(f"[sync] {what}: {type(e).__name__} ({code}); waiting {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"{what} still failing after {tries} tries: {last}")


def _manifest_path():
    # one record per process: the two GPU processes share P.local, and a shared file loses updates
    import os
    return P.local / f"sync_manifest_{os.getpid()}.json"


def _sig(f):
    s = Path(f).stat()
    return [s.st_size, s.st_mtime_ns]


def _matching(patterns):
    out = []
    for f in P.root.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(P.root).as_posix()
        if rel.startswith("code/"):
            continue
        if any(fnmatch.fnmatch(rel, p) for p in patterns) and not any(fnmatch.fnmatch(rel, g) for g in IGNORE):
            out.append(rel)
    return sorted(out)


def _base_path():
    return P.local / "sync_manifest_base.json"     # what was PULLED: seeds a new process's record


def _read(mp):
    try:
        return json.loads(mp.read_text()) if mp.exists() else {}
    except Exception:
        return {}


def _load_manifest():
    """This process's record of files known to match the repo. A new process (e.g. the GPU 1 worker) starts from
    the pulled-files record, so it never pushes back a pulled file that another machine has since updated."""
    mp = _manifest_path()
    return _read(mp) if mp.exists() else _read(_base_path())


def _write_atomic(mp, m):
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_name(mp.name + ".tmp")
    tmp.write_text(json.dumps(m))
    tmp.replace(mp)


def _remember(rels, pulled=False):
    m = _load_manifest()
    sigs = {}
    for rel in rels:
        try:
            sigs[rel] = _sig(P.root / rel)
        except OSError:
            pass
    m.update(sigs)
    _write_atomic(_manifest_path(), m)
    if pulled:
        b = _read(_base_path())
        b.update(sigs)
        _write_atomic(_base_path(), b)


def changed_files(patterns=ESSENTIAL):
    m = _load_manifest()
    return [rel for rel in _matching(patterns) if m.get(rel) != _sig(P.root / rel)]


def _check_no_secrets(paths):
    """§3.2: abort an upload if a file looks like it contains an HF token."""
    pat = re.compile(rb"hf_[A-Za-z0-9]{30,}")
    for p in paths:
        p = Path(p)
        if p.is_file() and p.stat().st_size < 50 * 2**20 and pat.search(p.read_bytes()):
            raise RuntimeError(f"refusing to upload {p}: it contains something that looks like an HF token")


def push(code=False, note=""):
    api, repo = _api()
    retry(lambda: api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True), "create state repo")
    if code:
        cands = [P.root / env.CODE_ZIP, P.root.parent / env.CODE_ZIP, Path.home() / env.CODE_ZIP, Path.cwd() / env.CODE_ZIP]
        cands += sorted(Path("/kaggle/input").glob(f"*/{env.CODE_ZIP}")) if Path("/kaggle/input").is_dir() else []
        z = next((c for c in cands if c.is_file()), None)
        if z is None:
            raise FileNotFoundError(f"{env.CODE_ZIP} not found in {[str(c) for c in cands]}")
        _check_no_secrets([z])
        retry(lambda: api.upload_file(path_or_fileobj=str(z), path_in_repo=f"code/{env.CODE_ZIP}", repo_id=repo,
                                      repo_type="dataset", commit_message="code zip"), "upload code")
        print(f"[sync] uploaded {env.CODE_ZIP} ({z.stat().st_size / 1e3:.0f} KB)")
    changed = changed_files()
    if changed:
        from huggingface_hub import CommitOperationAdd
        _check_no_secrets([P.root / r for r in changed])
        for a in range(0, len(changed), 150):
            batch = changed[a:a + 150]
            ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(P.root / rel)) for rel in batch]
            retry(lambda: api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                                            commit_message=note or "state push"), "upload state")
        _remember(changed)
    print(f"[sync] pushed {len(changed)} changed file(s) to https://huggingface.co/datasets/{repo}")
    return repo


def pull(include_code=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError
    api, repo = _api()
    try:
        retry(lambda: snapshot_download(repo, repo_type="dataset", local_dir=str(P.root), token=api.token,
                                        allow_patterns=ESSENTIAL + (["code/*"] if include_code else [])), "pull state")
    except RepositoryNotFoundError:
        print(f"[sync] {repo} does not exist yet (first run): nothing to pull")
        return repo
    _remember(_matching(ESSENTIAL), pulled=True)
    print(f"[sync] pulled {repo} into {P.root}")
    return repo


def pull_paths(patterns):
    """Fetch only some paths (e.g. one run's metrics) without touching the rest."""
    from huggingface_hub import snapshot_download
    api, repo = _api()
    retry(lambda: snapshot_download(repo, repo_type="dataset", local_dir=str(P.root), token=api.token,
                                    allow_patterns=list(patterns)), "pull paths")
    _remember(_matching(list(patterns)), pulled=True)


def maybe_push(note=""):
    """After every result / checkpoint. Only on platforms with P.sync (Kaggle, Colab). Never raises."""
    if not getattr(P, "sync", False):
        return
    try:
        push(note=note)
    except Exception as e:
        if not _warned["push"]:
            print(f"[sync] push failed ({type(e).__name__}: {e}); run qk.sync.push() before the session ends")
            _warned["push"] = True


def push_run(rid, note=""):
    """Upload EVERY file of runs/<rid>/ (ignoring the changed-file record), so a finished or paused run is always
    complete in the state repo even if another process's push raced with this one. Never raises."""
    if not getattr(P, "sync", False):
        return
    try:
        from huggingface_hub import CommitOperationAdd
        api, repo = _api()
        rels = [r for r in _matching([f"runs/{rid}/*"])]
        if not rels:
            return
        _check_no_secrets([P.root / r for r in rels])
        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(P.root / r)) for r in rels]
        retry(lambda: api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                                        commit_message=note or f"{rid} (all files)"), f"push run {rid}")
        _remember(rels)
        print(f"[sync] {rid}: all {len(rels)} run file(s) pushed", flush=True)
    except Exception as e:
        print(f"[sync] push_run {rid} failed ({type(e).__name__}: {e}); the session-end push will retry", flush=True)
