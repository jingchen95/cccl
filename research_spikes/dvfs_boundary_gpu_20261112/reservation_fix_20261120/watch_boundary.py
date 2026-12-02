#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Watch and retrieve one existing boundary capture job. Never submit, resubmit, cancel or analyze.

Each poll and fetch attempt is preserved in a new file/directory. A scheduler
terminal state is not an experimental PASS; missing/failed fetches remain named
as such. CLI defaults to five-minute polling; --once does one query/fetch pass.
The caller starts this watcher as a persistent process and retains its log.
"""

from __future__ import annotations

import argparse
import datetime
from functools import partial
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time
from zoneinfo import ZoneInfo


TARGET = "jchen@lille.grid5000.fr"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
       "-J", "jchen@access.grid5000.fr"]
REMOTE_ROOT = '/home/jchen/g5k/boundary_mean_timing_20261113_648191a8e59f'
TERMINAL = {"terminated", "error", "cancelled", "canceled"}


class WatchError(ValueError):
    """Query/fetch evidence failed; never treated as scheduler completion."""


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def job_number(value):
    text = str(value)
    if re.fullmatch(r"[1-9][0-9]*", text) is None:
        raise WatchError("job ID must be positive decimal digits")
    return int(text)


def remote_directory(value):
    path = PurePosixPath(str(value))
    if not path.is_absolute() or ".." in path.parts or any(c in str(value) for c in ("\0", "\n", "\r")):
        raise WatchError("remote root must be an absolute path without parent traversal or control characters")
    return str(path)


def timestamps():
    now = datetime.datetime.now(datetime.timezone.utc)
    return dict(utc=now.isoformat(), stockholm=now.astimezone(ZoneInfo("Europe/Stockholm")).isoformat())


def query_job(job_id, *, execute=subprocess.run, target=TARGET):
    number = job_number(job_id)
    command = "oarstat -fj " + shlex.quote(str(number)) + " -J"
    argv = [*SSH, target, command]
    result = execute(argv, capture_output=True, text=True, check=False, timeout=60)
    if result.returncode:
        raise WatchError(f"scheduler query failed ({result.returncode}): {result.stderr.strip()}")
    try:
        document = json.loads(result.stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise WatchError("scheduler query did not return valid JSON") from error
    record = document.get(str(number)) if isinstance(document, dict) else None
    if record is None and isinstance(document, dict) and str(document.get("id")) == str(number):
        record = document
    if not isinstance(record, dict) or not isinstance(record.get("state"), str) or not record["state"].strip():
        raise WatchError("scheduler response has no state for the declared job")
    return dict(job_id=number, state=record["state"], scheduler_record=record,
                argv=argv, stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)


def fetch_job(job_id, remote_root, output, *, execute=subprocess.run, target=TARGET, prefix="results_"):
    """Read remote paths and copy into a NEW fetch attempt; no --delete or result interpretation."""
    number = job_number(job_id)
    root = remote_directory(remote_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    names = [f"{prefix}{number}", f"OAR_{number}.out", f"OAR_{number}.err", "frontend_check.json"]
    script = "import json,pathlib\nroot=pathlib.Path(" + repr(root) + ")\nnames=" + repr(names) + "\n" + """
names+=sorted({p.name for pattern in ('submission*.json','submitted*.json','job_submission*.json') for p in root.glob(pattern) if p.is_file()})
print(json.dumps([dict(name=n,exists=(root/n).exists(),is_dir=(root/n).is_dir()) for n in names]))
"""
    argv = [*SSH, target, "python3 -B -c " + shlex.quote(script)]
    probe = execute(argv, capture_output=True, text=True, check=False, timeout=60)
    atomic_json(output / "remote_inventory_query.json", dict(argv=argv, returncode=probe.returncode,
                stdout=probe.stdout, stderr=probe.stderr))
    if probe.returncode:
        result = dict(status="FETCH_FAILED", errors=[f"remote inventory query failed ({probe.returncode})"],
                      missing=[], copied=[], formal_result=False)
        atomic_json(output / "fetch_manifest.json", result)
        return result
    try:
        inventory = json.loads(probe.stdout)
        if not isinstance(inventory, list):
            raise ValueError
        if any(not isinstance(row, dict) or not isinstance(row.get("name"), str)
               or PurePosixPath(row["name"]).name != row["name"] or row["name"] in (".", "..")
               for row in inventory):
            raise ValueError
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise WatchError("invalid remote evidence inventory") from error
    atomic_json(output / "remote_inventory.json", inventory)
    copied, errors = [], []
    missing = [row["name"] for row in inventory if not row.get("exists")]
    for row in inventory:
        if not row.get("exists"):
            continue
        name = row["name"]
        remote_path = str(PurePosixPath(root) / name)
        destination = output / name
        if row.get("is_dir"):
            destination.mkdir()
            remote_path += "/"
        # No shell locally. Quoting protects the remote source argument used by rsync's SSH transport.
        transfer = ["rsync", "-a", "--partial", "-e", shlex.join(SSH),
                    target + ":" + shlex.quote(remote_path), str(destination)]
        result = execute(transfer, capture_output=True, text=True, check=False, timeout=600)
        atomic_json(output / f"transfer_{len(copied) + len(errors):03d}.json", dict(argv=transfer,
                    returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        if result.returncode:
            errors.append(f"{name}: rsync exit {result.returncode}: {result.stderr.strip()}")
        elif destination.exists():
            copied.append(name)
        else:
            errors.append(f"{name}: rsync reported success but destination is absent")
    required = set(names[:3])
    absent = sorted(required - set(copied))
    hashes = {}
    for name in copied:
        path = output / name
        candidates = sorted(path.rglob("*")) if path.is_dir() and not path.is_symlink() else [path]
        for file in candidates:
            if file.is_symlink():
                hashes[str(file.relative_to(output))] = dict(symlink=os.readlink(file))
            elif file.is_file():
                digest = hashlib.sha256()
                with file.open("rb") as stream:
                    for data in iter(lambda: stream.read(1048576), b""):
                        digest.update(data)
                hashes[str(file.relative_to(output))] = dict(sha256=digest.hexdigest(), bytes=file.stat().st_size)
    result = dict(status="FETCH_FAILED" if errors else "TERMINAL_INCOMPLETE_EVIDENCE" if absent else "TERMINAL_EVIDENCE_FETCHED",
                  copied=copied, missing=sorted(set(missing) | set(absent)), errors=errors, formal_result=False,
                  local_artifacts=hashes,
                  scope="retrieval only; scheduler completion and copied files are not an experimental PASS")
    atomic_json(output / "fetch_manifest.json", result)
    return result


def watch(job_id, remote_root, output, *, interval_seconds=300, once=False, query=None, fetch=None,
          sleep=time.sleep, stamp=timestamps):
    number, root = job_number(job_id), remote_directory(remote_root)
    if not isinstance(interval_seconds, int) or interval_seconds < 1:
        raise WatchError("poll interval must be a positive integer")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    query = query_job if query is None else query
    fetch = fetch_job if fetch is None else fetch
    status = dict(schema_version=1, job_id=number, remote_root=root, watcher_pid=os.getpid(),
                  started=stamp(), last_poll=None, poll_count=0, query_errors=0,
                  status="WATCHING", terminal=False, formal_result=False,
                  operations="query and retrieve only; no submit/resubmit/cancel/analyze")
    atomic_json(output / "watch_status.json", status)
    while True:
        status["poll_count"] += 1
        polled = dict(sequence=status["poll_count"], timestamp=stamp())
        status["last_poll"] = polled["timestamp"]
        try:
            observation = query(number)
            state = observation.get("state")
            if observation.get("job_id") != number or not isinstance(state, str) or not state.strip():
                raise WatchError("query callback returned the wrong job or no scheduler state")
            terminal = state.casefold() in TERMINAL
            polled.update(status="QUERY_OK", observation=observation, terminal=terminal)
            status.update(status="WATCHING", state=state, terminal=terminal)
            status.pop("error", None)
            if terminal:
                directory = output / f"fetch_{status['poll_count']:06d}"
                fetched = fetch(number, root, directory)
                polled["fetch"] = fetched
                status.update(status=fetched["status"], fetch_directory=str(directory), fetch=fetched)
        except Exception as error:
            status["query_errors"] += 1
            polled.update(status="QUERY_OR_FETCH_ERROR", error=str(error))
            # A failed query never supplies a terminal transition. Prior state remains explicitly historical.
            status.update(status="QUERY_OR_FETCH_RETRY_PENDING", terminal=False, error=str(error))
        atomic_json(output / f"poll_{status['poll_count']:06d}.json", polled)
        atomic_json(output / "watch_status.json", status)
        print(json.dumps({key: status.get(key) for key in ("job_id", "status", "state", "last_poll", "terminal")}), flush=True)
        if once or status["status"] in ("TERMINAL_EVIDENCE_FETCHED", "TERMINAL_INCOMPLETE_EVIDENCE"):
            return status
        sleep(interval_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--site", choices=("lille", "nancy"), default="lille")
    parser.add_argument("--result-prefix", choices=("results_", "chain_"), default="results_")
    parser.add_argument("--output", required=True, type=Path, help="new watcher directory only")
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    try:
        target = f"jchen@{args.site}.grid5000.fr"
        result = watch(args.job_id, args.remote_root, args.output, interval_seconds=args.interval_seconds, once=args.once,
                       query=partial(query_job, target=target),
                       fetch=partial(fetch_job, target=target, prefix=args.result_prefix))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 1 if result["status"] in ("QUERY_OR_FETCH_RETRY_PENDING", "FETCH_FAILED") else 0


if __name__ == "__main__":
    raise SystemExit(main())
