# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small durable result journal and atomic stage checkpoints for CPU comparisons.

Each stage has its own scoring budget/cache. Resuming an interrupted stage replays its deterministic control flow;
durably completed scores are read from the journal and still count against that stage's logical evaluation budget.
An interrupted simulation without a committed result may run again; its result never entered the search. Completed
simulation time and completed scoring calls, including work before interruption, are recorded in the journal.
"""

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(name, path)
        else:
            os.link(name, path)  # exclusive publication: never replace a result created while the run was in progress
    finally:
        if os.path.exists(name):
            os.unlink(name)


class ComparisonCheckpoint:
    def __init__(self, directory, identity, protocol, identity_now, resume=False):
        self.directory = Path(directory) if directory is not None else None
        self.identity_now = identity_now
        self.identity, self.protocol = identity, protocol
        self.records, self.replayed_calls = {}, 0
        self.state = {"version": 1, "identity": identity, "protocol": protocol, "units": {}, "attempts": []}
        self.journal = None
        if self.directory is not None:
            state_path = self.directory / "checkpoint.json"
            if self.directory.exists() and any(self.directory.iterdir()) and not resume:
                raise ValueError("checkpoint directory already contains work; use resume or a new directory")
            if resume:
                if not state_path.exists():
                    raise ValueError("no checkpoint exists to resume")
                self.state = json.loads(state_path.read_text())
                if (self.state.get("identity_invalid") or self.state["identity"] != identity
                        or digest(self.state["protocol"]) != digest(protocol)):
                    raise ValueError("checkpoint source/model/protocol identity differs")
                journal_path = self.directory / "evaluations.jsonl"
                if journal_path.exists():
                    # Only a final torn append is recoverable. A corrupt committed interior record is an error.
                    with journal_path.open("rb+") as stream:
                        while line := stream.readline():
                            if not line.endswith(b"\n"):
                                stream.truncate(stream.tell() - len(line))
                                break
                            try:
                                record = json.loads(line)
                            except (ValueError, UnicodeDecodeError):
                                if stream.read():
                                    raise ValueError("corrupt evaluation journal") from None
                                stream.truncate(stream.tell() - len(line))
                                break
                            key = (record["unit"], record["key"])
                            if key in self.records:
                                raise ValueError("duplicate evaluation journal entry")
                            self.records[key] = record
            else:
                self.directory.mkdir(parents=True, exist_ok=True)
                atomic_json(state_path, self.state)
            self.journal = (self.directory / "evaluations.jsonl").open("a")
        elif resume:
            raise ValueError("resume requires checkpoint_dir")
        self.initial_record_counts = Counter(record["unit"] for record in self.records.values())
        self.initial_attempt_count = len(self.state["attempts"])
        self.assert_identity()

    def assert_identity(self):
        if self.identity_now() != self.identity:
            self.state["identity_invalid"] = True
            self.save()
            raise ValueError("source/model identity changed during comparison")

    def save(self):
        if self.directory is not None:
            atomic_json(self.directory / "checkpoint.json", self.state)

    def run(self, unit, operation):
        """Run operation(scoring_backend), or restore its completed JSON result."""
        self.assert_identity()
        if unit in self.state["units"]:
            return self.state["units"][unit]
        started, queried, reused = time.perf_counter(), 0, 0

        def evaluate(assignment, clocks, compute):
            nonlocal queried, reused
            queried += 1
            key = (unit, digest([assignment, clocks]))
            if key in self.records:
                reused += 1
                self.replayed_calls += 1
                record = self.records[key]
            else:
                begin = time.perf_counter()
                time_ms, energy_mj = compute()
                record = {"unit": unit, "key": key[1], "time_ms": time_ms, "energy_mj": energy_mj,
                          "simulation_s": time.perf_counter() - begin}
                # JSON rejects non-finite results before they can become a committed cache entry.
                line = json.dumps(record, separators=(",", ":"), allow_nan=False)
                if self.journal is not None:
                    self.journal.write(line + "\n")
                    self.journal.flush()
                    os.fsync(self.journal.fileno())
                self.records[key] = record
            return record["time_ms"], record["energy_mj"]

        try:
            result = operation(evaluate)
            self.assert_identity()
        except BaseException:
            self.state["attempts"].append({"unit": unit, "completed": False, "logical_queries": queried,
                                           "journal_hits": reused, "elapsed_s": time.perf_counter() - started})
            self.save()
            raise
        self.state["attempts"].append({"unit": unit, "completed": True, "logical_queries": queried,
                                       "journal_hits": reused, "elapsed_s": time.perf_counter() - started})
        # Normalize tuples once so an uninterrupted result and a restored result have the same representation.
        self.state["units"][unit] = json.loads(json.dumps(result, allow_nan=False))
        self.save()
        return self.state["units"][unit]

    def accounting(self):
        return {"completed_simulator_calls": len(self.records),
                "completed_simulation_s": sum(record["simulation_s"] for record in self.records.values()),
                "recorded_attempt_elapsed_s": sum(item["elapsed_s"] for item in self.state["attempts"]),
                "journal_hits_this_process": self.replayed_calls,
                "attempts": self.state["attempts"],
                "resume_policy": "completed stages restored; unfinished stages deterministically replayed with committed "
                                 "scores counted in the same logical budget, without re-simulation; one interrupted "
                                 "in-flight score without a committed result may repeat (unmeasured interruption overhead)"}

    def unit_accounting(self, prefix):
        records = [record for record in self.records.values() if record["unit"].startswith(prefix)]
        attempts = [attempt for attempt in self.state["attempts"] if attempt["unit"].startswith(prefix)]
        return {"elapsed_s": sum(attempt["elapsed_s"] for attempt in attempts),
                "elapsed_s_scope": "persisted cumulative stage-attempt wall time, including interrupted attempts "
                                   "caught by Python and resume replay overhead; excludes B shared setup",
                "simulation_s": sum(record["simulation_s"] for record in records),
                "completed_simulator_calls": len(records),
                "new_simulator_calls_this_process": len(records) - sum(
                    count for unit, count in self.initial_record_counts.items() if unit.startswith(prefix)),
                "elapsed_s_this_process": sum(attempt["elapsed_s"] for attempt in
                                                self.state["attempts"][self.initial_attempt_count:]
                                                if attempt["unit"].startswith(prefix))}

    def close(self):
        if self.journal is not None:
            self.journal.close()
