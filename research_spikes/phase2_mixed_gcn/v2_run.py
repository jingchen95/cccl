# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Versioned dry run, diagnostic gate, discovery and locked independent evaluation."""

import argparse
import json
import math
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import campaign
import panel
import v2_build
import v2_panel as design
import v2_stats as stats
from panel import GPUS, D, contract, digest, encode, write
from v2_stats import V


def sha(path):
    return digest(path.read_bytes())


def actions(data, ticket):
    for c in data["panels"]:
        yield "tiny", c + "_tiny", D["verify_repeats"], True
    for name in ticket["order"][0]:
        yield "verify", name, D["verify_repeats"], True
    for i, block in enumerate(ticket["order"]):
        for name in block:
            yield f"block{i}", name, 1, False


def specs(data, ticket, root):
    rows = {r["id"]: r for p in data["panels"].values() for r in p["rows"]}
    files = {}
    roles = data["panels"]["mixed"]["gate"]
    for stage, name, n, check in actions(data, ticket):
        c = name.split("_")[0]
        tiny = stage == "tiny"
        work = panel.workload(c, tiny)
        r = rows[data["panels"][c]["reference"] if tiny else name]
        path = design.plan_path(root, name)
        if name not in files:
            meta = contract.inspect_plan(path)
            if path.read_bytes() != panel.plan_bytes(work, r["mapping"], r["mhz"]):
                raise ValueError("CSV changed")
            files[name] = meta
        meta = files[name]
        args = [
            "--plan",
            "plans/" + path.name,
            "--input-mode",
            "batch-reset",
            "--shared-home",
            "gpu",
            "--nnz-per-row",
            str(meta["nnz_per_row"]),
            "--features",
            str(work["features"]),
            "--switch-mode",
            "drain",
            "--warmup",
            str(D["timing_warmup"]),
            "--repeats",
            str(n),
            "--output",
            f"runs/{ticket['phase']}-{stage}/{name}",
        ]
        if check:
            args.append("--checksum")
        if ticket["phase"] == "gate" and stage == "verify" and name == roles["eft"]:
            args.append("--profile-check")
        yield stage, name, args, meta, work, r, n, check


def summarize(data, root):
    result = {
        "freeze": sha(root / "v2.json"),
        "hardware": "NOT RUN",
        "prior": data["profiles"]["source"],
        "cohorts": {},
        "phases": {},
    }
    for c, p in data["panels"].items():
        result["cohorts"][c] = {
            k: p[k]
            for k in ("maps", "vectors", "reference", "gate", "staged", "predictions")
        }
    for phase in ("gate", "discovery"):
        path = root / (phase + ".json")
        calls = list(specs(data, design.ticket(data, phase), root))
        result["phases"][phase] = {
            "ticket": sha(path),
            "configurations": len(data["orders"][phase][0]),
            "processes": len(calls),
            "argv_sha256": digest(encode([x[2] for x in calls])),
            "app_replays": sum(x[6] + D["timing_warmup"] for x in calls),
            "model_seconds_excluding_tiny_profiles_setup_verification_overhead": sum(
                x[5]["ms"] * (x[6] + D["timing_warmup"]) / 1000
                for x in calls
                if x[0] != "tiny"
            ),
        }
    return result


def clocks(folder, checked, r):
    samples = defaultdict(list)
    for x in contract.read_csv(folder / "residency.csv"):
        samples[int(x["repeat"]), int(x["gpu"])].append(int(x["mhz"]))
    for obs in checked:
        actual = []
        for g in GPUS:
            series = samples[obs["repeat"], g]
            f = r["mhz"][g]
            share = sum(abs(x - f) <= V["poll_tolerance_mhz"] for x in series) / max(
                1, len(series)
            )
            if share < V["minimum_residency"]:
                raise ValueError("adjacent tick or low clock residency")
            actual.append(
                dict(
                    request=f,
                    median=statistics.median(series),
                    minimum=min(series),
                    maximum=max(series),
                    polls=len(series),
                    share=share,
                )
            )
        obs.update(residency=[x["share"] for x in actual], achieved_mhz=actual)


def profile_check(rows, uuid, target, prior):
    expected = {
        (s, op, i) for s in panel.SHAPES for op in ("spmm", "gemm") for i in range(3)
    }
    windows = defaultdict(list)
    for row in rows:
        shape = int(row["n"]), int(row["d"])
        op = row["op"]
        key = shape, op, int(row["rep"])
        count = int(row["iterations"])
        ms = float(row["total_ms"])
        mj = int(row["total_mj"])
        n = int(row["samples"])
        good = int(row["matching"])
        if (
            key not in expected
            or row["uuid"] != uuid
            or int(row["freq"]) != target
            or count < 1
            or not math.isfinite(ms)
            or ms < 1000
            or mj <= 0
            or n < 10
            or not V["minimum_residency"] * n <= good <= n
        ):
            raise ValueError("invalid isolated profile")
        expected.remove(key)
        windows[shape, op].append((count, ms / count, mj / count, good / n))
    if expected:
        raise ValueError("missing profile cell")
    curves = panel.curves(prior)
    report = []
    for (s, op), vals in sorted(windows.items()):
        if len({v[0] for v in vals}) != 1:
            raise ValueError("profile window sizes differ")
        idx = panel.SHAPES.index(s) if op == "spmm" else (3 if s[0] == 1048576 else 4)
        curve = curves[panel.NAMES[idx]]
        t = statistics.median(v[1] for v in vals)
        e = statistics.median(v[2] for v in vals)
        report.append(
            dict(
                shape=s,
                op=op,
                mhz=target,
                windows_count_ms_mJ_share=vals,
                ms=t,
                mJ=e,
                time_error_percent=100 * (t / curve.time_ms(target) - 1),
                energy_error_percent=100 * (e / curve.energy_mj(target) - 1),
            )
        )
    return report


def lock_confirmation(data, discovery):
    chosen = set()
    for c, p in data["panels"].items():
        chosen.update(stats.held_ids(p, discovery["cohorts"][c]))
    return {
        "phase": "confirmation",
        "freeze": discovery["freeze"],
        "status": "PROPOSED",
        "discovery_sha256": digest(encode(discovery) + b"\n"),
        "order": [
            [x for x in perm if x in chosen]
            for perm in data["orders"]["confirmation_priority"]
        ],
    }


def verify_build(manifest):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source"
        cmd = v2_build.stage(path)
        if (
            manifest["identity"] != design.identity()
            or manifest["checkpoint"] != V["checkpoint"]
            or not manifest["nvcc"]
            or len(manifest["binary"]) != 64
            or manifest["source"] != sha(path / "mixed.cu")
            or [x for x in manifest["cmd"] if not x.startswith("-I")]
            != [x for x in cmd if not x.startswith("-I")]
        ):
            raise ValueError("build identity mismatch")


def stored(root, phase):
    return root / (phase + "_report.json")


def analyze(data, root, ticket, build=None, discovery=None):
    """Either execute once in a new directory or re-validate the entire saved sequence offline."""
    phase = ticket["phase"]
    calls = list(specs(data, ticket, root))
    out = root / "runs" / phase
    log = out / "sequence.jsonl"
    if build:
        binary = build / "mixed"
        manifest = json.loads((build / "build_v2.json").read_bytes())
        verify_build(manifest)
        if (
            sha(binary) != manifest["binary"]
            or sha(build / "mixed.cu") != manifest["source"]
        ):
            raise ValueError("wrong binary or source")
        supported = campaign.probe(
            {"panels": {"phase": {"rows": [x[5] for x in calls]}}}
        )
        out.mkdir(parents=True)
        write(
            out / "receipt.json",
            dict(ticket=digest(encode(ticket)), build=manifest, supported=supported),
        )
    receipt = json.loads((out / "receipt.json").read_bytes())
    verify_build(receipt["build"])
    needed = {f for x in calls for f in x[5]["mhz"]}
    needed.update(ticket.get("profiles", []))
    if (
        receipt["ticket"] != digest(encode(ticket))
        or len(receipt["supported"]) != 4
        or any(not needed.issubset(s) for s in receipt["supported"].values())
    ):
        raise ValueError("inconsistent receipt or clock support")
    if discovery and (
        receipt["build"] != discovery["receipt"]["build"]
        or sorted(receipt["supported"].values())
        != sorted(discovery["receipt"]["supported"].values())
    ):
        raise ValueError(
            "confirmation requires the discovery build and frequency support"
        )
    saved = [] if build else [json.loads(x) for x in log.read_text().splitlines()]
    if not build and len(saved) != len(calls):
        raise ValueError("incomplete phase")
    records = {c: defaultdict(list) for c in data["panels"]}
    profiles = []
    devices = None
    costs = defaultdict(float)
    checks = {}
    for i, spec in enumerate(calls):
        stage, name, args, meta, _, row, _, check = spec
        folder = root / "runs" / (phase + "-" + stage) / name
        if sha(design.plan_path(root, name)) != meta["sha256"]:
            raise ValueError("changed plan")
        if build:
            if sha(binary) != receipt["build"]["binary"]:
                raise ValueError("binary changed")
            folder.mkdir(parents=True)
            start = time.monotonic()
            with (folder / "log.txt").open("xb") as stream:
                subprocess.run(
                    [str(binary), *args],
                    cwd=root,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            elapsed = time.monotonic() - start
        else:
            elapsed = saved[i]["process_s"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid process duration")
        proof = dict(
            args=args,
            binary=receipt["build"]["binary"],
            exit=0,
            process_s=elapsed,
            files={f.name: sha(f) for f in folder.iterdir() if f.is_file()},
        )
        if build:
            with log.open("ab") as stream:
                stream.write(encode(proof) + b"\n")
        elif proof != saved[i]:
            raise ValueError("changed order, exit or raw artifacts")
        if devices is None:
            devices = dict(
                enumerate(
                    contract.parse_sidecar(folder / (name + ".execution.txt"))[
                        "device_order"
                    ].split(";")
                )
            )
            if set(devices) != set(GPUS) or set(devices.values()) != set(
                receipt["supported"]
            ):
                raise ValueError("device mismatch")
        checked = campaign.valid_runs(folder, spec, devices)
        if stage != "tiny":
            clocks(folder, checked, row)
        if "--profile-check" in args:
            for f in V["profile_mhz"]:
                profiles.extend(
                    profile_check(
                        contract.read_csv(folder / f"profiles_{f}.csv"),
                        devices[0],
                        f,
                        data["profiles"],
                    )
                )
        costs["process_seconds"] += elapsed
        if check:
            checks[name] = checked
            costs["verification_replay_J"] += sum(x["J"] for x in checked)
        else:
            costs["timed_replay_J"] += checked[0]["J"]
            records[name.split("_")[0]][name].append(
                dict(block=int(stage[5:]), **checked[0])
            )
    cohorts = {}
    if phase == "gate" and sorted(x["mhz"] for x in profiles) != sorted(
        V["profile_mhz"] * 6
    ):
        raise ValueError("missing operator transport check")
    for c, p in data["panels"].items():
        cohorts[c] = (
            stats.diagnostic(p, records[c])
            if phase == "gate"
            else stats.discovery_result(p, records[c])
            if phase == "discovery"
            else stats.confirmation(p, discovery["cohorts"][c], records[c])
        )
    return {
        "phase": phase,
        "freeze": ticket["freeze"],
        "receipt": receipt,
        "devices": list(devices.values()),
        "sequence_sha256": sha(log),
        "costs": dict(
            costs,
            unmetered="warmups, setup, CPU, isolated probes outside application accounting",
        ),
        "verification": checks,
        "profiles": profiles,
        "cohorts": cohorts,
    }


def run(data, args):
    root = args.root
    phase = args.phase
    discovery = None
    if phase == "confirmation":
        discovery = analyze(data, root, design.ticket(data, "discovery"))
        if stored(root, "discovery").read_bytes() != encode(discovery) + b"\n":
            raise ValueError("stale discovery")
        ticket = lock_confirmation(data, discovery)
        if (root / "confirmation.json").read_bytes() != encode(ticket) + b"\n":
            raise ValueError("confirmation selection changed")
    else:
        ticket = design.ticket(data, phase)
    build = None
    if args.command == "execute":
        if (
            not args.approved_gpu_and_clocks
            or args.approved_ticket != sha(root / (phase + ".json"))
            or data["profiles"]["source"] != "MEASURED_PRIOR"
        ):
            raise ValueError(
                "requires separate approval and exact prior-based phase ticket"
            )
        build = args.build.resolve()
        if phase == "discovery":
            gate = analyze(data, root, design.ticket(data, "gate"))
            if stored(root, "gate").read_bytes() != encode(gate) + b"\n":
                raise ValueError("gate report mismatch")
            if (
                json.loads((build / "build_v2.json").read_bytes())
                != gate["receipt"]["build"]
            ):
                raise ValueError("gate build changed")
    report = analyze(data, root, ticket, build, discovery)
    dest = stored(root, phase)
    if dest.exists() and dest.read_bytes() != encode(report) + b"\n":
        raise ValueError("report conflict")
    if not dest.exists():
        write(dest, report)
    if phase == "discovery":
        path = root / "confirmation.json"
        locked = lock_confirmation(data, report)
        if path.exists() and path.read_bytes() != encode(locked) + b"\n":
            raise ValueError("confirmation ticket conflict")
        if not path.exists():
            write(path, locked)
        print("confirmation ticket", sha(path))
    print(dest, sha(dest))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for op in ("prepare", "preview", "analyze", "execute"):
        p = sub.add_parser(op)
        p.add_argument("root", type=Path)
        if op == "prepare":
            p.add_argument("--prior", type=Path)
        else:
            p.add_argument("--sha", required=True)
        if op in ("analyze", "execute"):
            p.add_argument(
                "--phase", required=True, choices=["gate", "discovery", "confirmation"]
            )
        if op == "execute":
            p.add_argument("--build", type=Path, required=True)
            p.add_argument("--approved-ticket", required=True)
            p.add_argument(
                "--approved-gpu-and-clocks", action="store_true", required=True
            )
    args = parser.parse_args()
    if args.command == "prepare":
        print(
            design.prepare(
                args.root,
                json.loads(args.prior.read_bytes()) if args.prior else panel.fixture(),
            )
        )
        return
    data = design.load(args.root, args.sha)
    if args.command == "preview":
        print(encode(summarize(data, args.root)).decode())
    else:
        run(data, args)


if __name__ == "__main__":
    main()
