"""Build QTL_Revision_code.zip (qk/ + the self-test) with a CODE_HASH for provenance.
    python3 tools/make_code_zip.py && python3 tools/hf_state.py push-code
Refuses to build if any file looks like it contains an HF token."""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "QTL_Revision_code.zip"
files = sorted(f for f in (root / "qk").rglob("*.py") if "__pycache__" not in f.parts)
files += [root / "tools" / "selftest_cpu.py"]
pat = re.compile(rb"hf_[A-Za-z0-9]{30,}")
h = hashlib.sha256()
for f in files:
    b = f.read_bytes()
    if pat.search(b):
        sys.exit(f"REFUSED: {f} contains something that looks like an HF token")
    h.update(f.relative_to(root).as_posix().encode() + b"\0" + b)
code_hash = h.hexdigest()[:16]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(root).as_posix())
    z.writestr("CODE_HASH", code_hash)
print(f"{out.name}: {len(files)} files, {out.stat().st_size / 1024:.0f} KB, CODE_HASH {code_hash}")
