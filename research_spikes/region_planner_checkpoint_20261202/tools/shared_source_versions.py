#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Which version of each repository source did an experiment's build record?

For every given build/deployment manifest, extract (path, sha256) pairs (sha256 lists, JSON maps/records, logs).
A recorded path is mapped to a repository path by its first anchor (cudax/include/, libcudacxx/include/, cub/cub/,
thrust/thrust/, research_spikes/), or, without an anchor, by basename among the git-tracked research sources.
The recorded hash is compared with the working tree, with HEAD and with every commit that touched that path.

  MATCH_WORKTREE    identical to the current working tree file
  MATCH_COMMIT      identical to a committed version only (listed)
  DIFFERS           the path exists here but no local version has this hash (needs a snapshot)
  UNTRACKED_SAME    untracked file in the working tree, identical
  UNTRACKED_DIFFERS untracked file in the working tree, different content
  NO_LOCAL_PATH     recorded path has no counterpart in this repository (external tree, e.g. DEFT)

Read-only. usage: shared_source_versions.py REPO OUT_PREFIX LABEL=MANIFEST [LABEL=MANIFEST ...]
(MANIFEST relative to REPO). Writes OUT_PREFIX.tsv (one row per pair) and OUT_PREFIX.summary.tsv.
"""
import collections
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ANCHORS = ("cudax/include/", "libcudacxx/include/", "cub/cub/", "thrust/thrust/", "research_spikes/")
HEX = re.compile(r"\b[0-9a-f]{64}\b")
SOURCE_EXT = (".cu", ".cuh", ".h", ".hpp", ".cpp", ".inl", ".sh", ".py", ".txt", ".cmake", ".oar", ".sbatch")


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True).stdout


def pairs_from_json(obj):
    if isinstance(obj, dict):
        low = {k.lower(): k for k in obj}
        p = next((obj[low[k]] for k in ("path", "file", "source", "relative_path", "name") if k in low and isinstance(obj[low[k]], str)), None)
        h = next((obj[low[k]] for k in ("sha256", "sha", "hash", "digest") if k in low and isinstance(obj[low[k]], str)), None)
        if p and h and HEX.fullmatch(h):
            yield p, h
        for k, v in obj.items():
            if isinstance(v, str) and HEX.fullmatch(v) and ("/" in k or "." in k):
                yield k, v
            elif HEX.fullmatch(k) and isinstance(v, str):
                yield v, k
            else:
                yield from pairs_from_json(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from pairs_from_json(v)


def pairs_from_text(text):
    for line in text.splitlines():
        hs = HEX.findall(line)
        if len(hs) != 1:
            continue
        for tok in re.split(r"[\s\"',:=()\[\]{}]+", line.replace(hs[0], " ")):
            if "." in tok and re.search(r"[A-Za-z]", tok) and tok.endswith(SOURCE_EXT + (".cuh",)):
                yield tok, hs[0]


def extract(path):
    text = path.read_text(errors="replace")
    if path.suffix == ".json":
        try:
            return list(pairs_from_json(json.loads(text)))
        except json.JSONDecodeError:
            pass
    return list(pairs_from_text(text))


def main():
    repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    tracked = set(git(repo, "ls-files").decode().splitlines())
    by_base = collections.defaultdict(list)
    for t in tracked:
        if t.startswith("research_spikes/") and t.endswith(SOURCE_EXT):
            by_base[Path(t).name].append(t)
    history_cache = {}

    def history(rel):
        if rel not in history_cache:
            hs = {}
            for c in git(repo, "log", "--format=%h", "--", rel).decode().split():
                data = git(repo, "show", f"{c}:{rel}", check=False)
                if data:
                    hs.setdefault(hashlib.sha256(data).hexdigest(), c)
            history_cache[rel] = hs
        return history_cache[rel]

    rows = []
    for spec in sys.argv[3:]:
        label, manifest = spec.split("=", 1)
        seen = set()
        for p, h in extract(repo / manifest):
            if (p, h) in seen:
                continue
            seen.add((p, h))
            rel = next((p[p.index(a):] for a in ANCHORS if a in p), None)
            how = "anchor"
            if rel is None:
                cands = by_base.get(Path(p).name, [])
                if len(cands) != 1:
                    continue  # not a repository source (or ambiguous); not part of this check
                rel, how = cands[0], "basename"
            local = repo / rel
            if not local.is_file():
                status, detail = "NO_LOCAL_PATH", ""
            else:
                wt = hashlib.sha256(local.read_bytes()).hexdigest()
                if rel not in tracked:
                    status, detail = ("UNTRACKED_SAME" if wt == h else "UNTRACKED_DIFFERS"), ""
                elif wt == h:
                    status, detail = "MATCH_WORKTREE", ""
                else:
                    c = history(rel).get(h)
                    status, detail = ("MATCH_COMMIT", c) if c else ("DIFFERS", "")
            rows.append((label, status, h, rel, how, detail, manifest, p))
    with open(f"{out}.tsv", "w") as f:
        f.write("label\tstatus\tsha256\trepo_path\tmapped_by\tcommit\tmanifest\trecorded_path\n")
        for r in sorted(rows):
            f.write("\t".join(r) + "\n")
    summary = collections.Counter((r[0], r[1]) for r in rows)
    with open(f"{out}.summary.tsv", "w") as f:
        f.write("label\tstatus\tcount\n")
        for (label, status), n in sorted(summary.items()):
            f.write(f"{label}\t{status}\t{n}\n")
    for (label, status), n in sorted(summary.items()):
        print(f"{label}\t{status}\t{n}")
    for r in sorted(rows):
        if r[1] not in ("MATCH_WORKTREE", "UNTRACKED_SAME", "NO_LOCAL_PATH"):
            print("  ", r[0], r[1], r[2][:16], r[3], r[5])


if __name__ == "__main__":
    main()
