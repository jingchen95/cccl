#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Re-hash a deployed Blackwell chain directory against its DEPLOY_FILES.json: every listed file has its sha256 and
chain/ and cpu_tree/ hold no unlisted file. Exit 0 only on an exact match. Reads files only.
  usage: check_deploy.py DEPLOY_DIR"""
import hashlib
import json
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1]).resolve()
    listed = json.loads((root / "DEPLOY_FILES.json").read_text())["files"]
    problems = [name for name, digest in listed.items()
                if not (root / name).is_file() or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    for top in ("chain", "cpu_tree"):
        problems += [f"unlisted {p.relative_to(root)}" for p in (root / top).rglob("*")
                     if p.is_file() and str(p.relative_to(root)) not in listed and "__pycache__" not in p.parts]
    if problems:
        print("STOP: deployment differs:", *problems[:20], sep="\n  ")
        return 5
    print(f"deployment verified: {len(listed)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
