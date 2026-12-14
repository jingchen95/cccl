# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU commands by default. Only execute runs hardware, after separate authorization."""

import argparse
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import panel
import reference
from panel import GPUS, D, contract, digest, encode, write


def load(root, sha):
    raw = (root / "freeze.json").read_bytes()
    if digest(raw) != sha:
        raise ValueError("wrong freeze")
    data = json.loads(raw)
    if raw != encode(panel.freeze(data["profiles"])) + b"\n":
        raise ValueError("cannot reproduce manifest")
    return data


def commands(frozen):
    panels = frozen["panels"]
    for cohort in panels:
        yield "tiny", cohort + "_tiny", True, D["verify_repeats"]
    for name in frozen["orders"][0]:
        yield "verify", name, True, D["verify_repeats"]
    for p in panels.values():
        yield "pilot", p["reference"], False, D["pilot_repeats"]
    for i, order in enumerate(frozen["orders"]):
        for name in order:
            yield f"block{i + 1}", name, False, 1


def specs(frozen, root):
    by_id = {r["id"]: r for p in frozen["panels"].values() for r in p["rows"]}
    files = {}
    for stage, name, check, count in commands(frozen):
        cohort = name.split("_")[0]
        tiny = stage == "tiny"
        work = panel.workload(cohort, tiny)
        r = by_id[frozen["panels"][cohort]["reference"] if tiny else name]
        path = root / "plans" / (name + ".csv")
        if name not in files:
            meta = contract.inspect_plan(path)
            if path.read_bytes() != panel.plan_bytes(work, r["mapping"], r["mhz"]):
                raise ValueError("CSV differs from freeze")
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
            str(count),
            "--output",
            f"runs/{stage}/{name}",
        ]
        if check:
            args.append("--checksum")
        yield (stage, name, args, meta, work, r, count, check)


def valid_runs(folder, spec, devices):
    stage, name, _, meta, work, r, count, check = spec
    side = contract.validate_sidecar(
        folder / (name + ".execution.txt"),
        meta,
        count,
        D["timing_warmup"],
        check,
        False,
        True,
        "drain",
    )["values"]
    slots = [None] * len(work["shapes"])
    for row in contract.read_csv(folder.parents[2] / "plans" / (name + ".csv")):
        slots[int(row["batch"])] = int(row["slot"])
    for key, expected in {
        "device_order": ";".join(devices[g] for g in GPUS),
        "layout": "row-major-v1",
        "shared_home": "gpu",
        "shared_pull_prologue": "1",
        "tasks": str(work["operator_tasks"]),
        "slot_homes": ";".join(f"{i}:{i // 2}" for i in range(8)),
        "batch_slots": ";".join(f"{i}:{s}" for i, s in enumerate(slots)),
    }.items():
        if side.get(key) != expected:
            raise ValueError(f"{name} bad {key}")
    # Tiny correctness windows can be shorter than an NVML counter update.
    if stage != "tiny":
        contract.validate_raw_runs(folder, [meta], count, check)
    seen = set()
    if contract.read_csv(folder / "switches.csv"):
        raise ValueError("unexpected switches")
    if check:
        reference.verify(folder, work, name, count)
    polls = defaultdict(list)
    for x in contract.read_csv(folder / "residency.csv"):
        g = int(x["gpu"])
        if x["plan"] != name or g not in GPUS or x["uuid"] != devices[g]:
            raise ValueError("poll identity")
        polls[int(x["repeat"]), g].append((float(x["t_ms"]), int(x["mhz"])))
    rows = []
    for raw in contract.read_csv(folder / "raw_runs.csv"):
        t = float(raw["time_ms"])
        e = float(raw["energy_mj"])
        i = int(raw["repeat"])
        if (
            raw["plan"] != name
            or i in seen
            or i not in range(count)
            or not math.isfinite(t)
            or t <= 0
            or int(raw["gpus"]) != 4
            or any(
                int(raw[k]) != meta[k]
                for k in ("slots", "features", "rows", "batches", "layers")
            )
        ):
            raise ValueError("invalid replay")
        seen.add(i)
        if raw["gpu_name"] != D["target"] or int(raw["switches"]):
            raise ValueError("platform or switch mismatch")
        pairs = [x.split("=") for x in raw["per_gpu_energy_mj"].split(";")]
        if (
            [x[0] for x in pairs] != list("0123")
            or any(
                len(x) != 2 or int(x[1]) < (0 if stage == "tiny" else 1) for x in pairs
            )
            or sum(int(x[1]) for x in pairs) != e
        ):
            raise ValueError("bad allocated energy")
        residency = []
        for g in GPUS:
            series = polls.pop((i, g), [])
            times = [x[0] for x in series]
            if any(not (0 <= x <= t) or f <= 0 for x, f in series) or times != sorted(
                set(times)
            ):
                raise ValueError("bad poll sequence")
            # Tiny verification windows can be shorter than one polling period.
            if stage != "tiny" and (
                len(times) < 10
                or max(b - a for a, b in zip([0] + times, times + [t]))
                > 5 * D["clock_poll_ms"]
            ):
                raise ValueError("missing clock coverage")
            share = sum(
                abs(f - r["mhz"][g]) <= D["clock_tolerance_mhz"] for _, f in series
            ) / max(1, len(series))
            if stage != "tiny" and share < D["minimum_residency"]:
                raise ValueError("requested clock not attained")
            residency.append(share)
        rows.append(
            {
                "source": "NEW_GPU_MEASURED",
                "repeat": i,
                "ms": t,
                "J": e / 1000,
                "residency": residency,
                "gpu_mJ": [int(x[1]) for x in pairs],
            }
        )
    if len(seen) != count or polls:
        raise ValueError("extra polls")
    return rows


def probe(frozen):
    def smi(*args):
        return (
            subprocess.check_output(
                ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True
            )
            .strip()
            .splitlines()
        )

    uuids = smi("--query-gpu=uuid")
    if len(set(uuids)) != 4 or len(uuids) != 4:
        raise ValueError("requires four allocated GPUs")
    result = {}
    required = {
        f
        for p in frozen["panels"].values()
        for r in p["rows"]
        if r["sampled"]
        for f in r["mhz"]
    }
    for uuid in uuids:
        pairs = [
            tuple(map(int, x.split(",")))
            for x in smi("-i", uuid, "--query-supported-clocks=mem,gr")
        ]
        top = max(m for m, _ in pairs)
        supported = sorted({g for m, g in pairs if m == top})
        if not required.issubset(supported):
            raise ValueError("unsupported candidate clock, stop before pilot")
        result[uuid] = supported
    return result


def numeric_summary(p, records):
    """The reference, eligibility and winner are local to one cohort."""
    eligible = {r["id"]: r for r in p["rows"] if r["sampled"]}
    if set(records) != set(eligible):
        raise ValueError("incomplete panel")
    rows = {}
    for name, blocks in records.items():
        if len(blocks) != D["blocks"] or any(
            not math.isfinite(x[k]) or x[k] <= 0 for x in blocks for k in ("ms", "J")
        ):
            raise ValueError("invalid block")
        times = [x["ms"] for x in blocks]
        rows[name] = {
            "ms": statistics.median(times),
            "J": statistics.median(x["J"] for x in blocks),
            "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
            "blocks": blocks,
        }
    result = {}
    ref = rows[p["reference"]]
    for s, picks in p["picks"].items():
        ratio = 1 + int(s) / 100
        cutoff = ref["ms"] * ratio
        statuses = {}
        for name, r in rows.items():
            statuses[name] = {
                "strict": r["ms"] <= cutoff,
                "paired_strict": [
                    a["ms"] <= b["ms"] * ratio
                    for a, b in zip(r["blocks"], ref["blocks"])
                ],
            }

        def winner(arm):
            return min(
                (
                    name
                    for name, r in eligible.items()
                    if statuses[name]["strict"] and panel.in_arm(r, arm)
                ),
                key=lambda name: (rows[name]["J"], rows[name]["ms"], name),
                default=None,
            )

        best = {arm: winner(arm) for arm in picks}
        u = best["uniform"]
        richest = best["rich"]

        def compare(name, arm):
            if name is None:
                return {"status": "no_predicted_pick"}
            if not statuses[name]["strict"]:
                return {
                    "id": name,
                    "status": "late",
                    "over_ms": rows[name]["ms"] - cutoff,
                }
            return {
                "id": name,
                "status": "strict",
                "regret_percent_vs_pool": 100
                * (
                    rows[name]["J"]
                    / rows[best["expanded"] if arm == "expanded" else richest]["J"]
                    - 1
                ),
                "saving_J_vs_uniform": rows[u]["J"] - rows[name]["J"],
            }

        result[s] = {
            "deadline_ms": cutoff,
            "feasibility": statuses,
            "best": best,
            "nonuniform_percent": None
            if best["nonuniform"] is None
            else 100 * (1 - rows[best["nonuniform"]]["J"] / rows[u]["J"]),
            "expanded_percent": 100 * (1 - rows[best["expanded"]]["J"] / rows[u]["J"]),
            "headroom_percent": 100 * (1 - rows[richest]["J"] / rows[u]["J"]),
            "selection": {arm: compare(name, arm) for arm, name in picks.items()},
        }
    return {"plans": rows, "slacks": result}


def break_even(incremental_setup_j, saving_j):
    if incremental_setup_j is None or saving_j is None:
        return "UNKNOWN"
    if not all(math.isfinite(x) for x in (incremental_setup_j, saving_j)):
        raise ValueError("bad costs")
    if saving_j <= 0:
        return "NO_POSITIVE_SAVING"
    return max(1, math.ceil(incremental_setup_j / saving_j))


def run(frozen, root, build, execute):
    if frozen["profiles"]["source"] != "MEASURED_PRIOR":
        raise ValueError("fixture cannot run on hardware")
    specs_list = list(specs(frozen, root))
    out = root / "runs"
    freeze_sha = digest(encode(frozen) + b"\n")
    if execute:
        manifest = json.loads((build / "build.json").read_bytes())
        binary = build / "mixed"
        if (
            digest(binary.read_bytes()) != manifest["binary"]
            or manifest["identity"] != panel.bundle()
        ):
            raise ValueError("build mismatch")
        supported = probe(frozen)
        out.mkdir()
        write(
            out / "receipt.json",
            {"freeze": freeze_sha, "build": manifest, "supported": supported},
        )
    receipt = json.loads((out / "receipt.json").read_bytes())
    if (
        receipt["freeze"] != freeze_sha
        or receipt["build"]["identity"] != panel.bundle()
    ):
        raise ValueError("stale run")
    if len(receipt["supported"]) != 4 or any(
        not {f for _, _, _, _, _, r, _, _ in specs_list for f in r["mhz"]}.issubset(
            clocks
        )
        for clocks in receipt["supported"].values()
    ):
        raise ValueError("device list or supported clocks")
    devices = None
    records = {"equal": defaultdict(list), "mixed": defaultdict(list)}
    pilot = {}
    observed_setup = defaultdict(float)
    log_path = out / "sequence.jsonl"
    log = [] if execute else [json.loads(x) for x in log_path.read_text().splitlines()]
    if not execute and len(log) != len(specs_list):
        raise ValueError("partial run")
    for idx, spec in enumerate(specs_list):
        stage, name, args, meta, _, _, _, _ = spec
        folder = out / stage / name
        if digest((root / "plans" / (name + ".csv")).read_bytes()) != meta["sha256"]:
            raise ValueError("plan changed")
        if execute:
            if folder.exists() or digest(binary.read_bytes()) != manifest["binary"]:
                raise ValueError("stale folder or binary")
            folder.mkdir(parents=True)
            with (folder / "log.txt").open("xb") as stream:
                subprocess.run(
                    [str(binary), *args],
                    cwd=root,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        proof = {
            "args": args,
            "binary": receipt["build"]["binary"],
            "exit": 0,
            "files": {
                f.name: digest(f.read_bytes())
                for f in sorted(folder.iterdir())
                if f.is_file()
            },
        }
        if execute:
            with log_path.open("ab") as stream:
                stream.write(encode(proof) + b"\n")
        elif proof != log[idx]:
            raise ValueError("order, exit or raw evidence changed")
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
                raise ValueError("UUID mapping")
        checked = valid_runs(folder, spec, devices)
        if stage.startswith("block"):
            records[name.split("_")[0]][name].append(checked[0])
        elif stage in ("verify", "pilot"):
            # Replay portions only. Excludes process startup, warmup and external host work.
            observed_setup[stage] += sum(x["J"] for x in checked)
        if stage == "pilot":
            pilot[name] = {
                k: statistics.stdev(x[k] for x in checked)
                / statistics.mean(x[k] for x in checked)
                for k in ("ms", "J")
            }
    return {
        "source": "NEW_GPU_MEASURED",
        "frontier": "sampled",
        "pilot_cv": pilot,
        "diagnostic_replay_J_only": dict(observed_setup),
        "cohorts": {
            c: numeric_summary(p, records[c]) for c, p in frozen["panels"].items()
        },
        "acquisition": {
            k: "UNKNOWN"
            for k in (
                "profiling_J",
                "solver_J",
                "materialization_J",
                "verification_J",
                "probes_J",
                "incremental_reset_J",
                "break_even_replays",
            )
        },
    }


def summary(frozen, root):
    calls = list(specs(frozen, root))
    result = {
        "source": "SIMULATED",
        "prior": frozen["profiles"]["source"],
        "hardware": "NOT RUN",
        "calls": len(calls),
        "replays": sum(D["timing_warmup"] + x[6] for x in calls),
        "freeze": digest(encode(frozen) + b"\n"),
        "hardware_commands_sha256": digest(encode([x[2] for x in calls])),
        "order_sha256": digest(encode(frozen["orders"])),
    }
    for c, p in frozen["panels"].items():
        rows = {r["id"]: r for r in p["rows"]}
        result[c] = {
            "source": "CPU_MODEL",
            "pool": len(rows),
            "sampled": sum(r["sampled"] for r in rows.values()),
            "maps": len({r["mapping_sha256"] for r in rows.values()}),
            "inputs": p["work"],
            "reference": p["reference"],
            "selection": {},
        }
        for s, picks in p["picks"].items():
            u = rows[picks["uniform"]]
            r = rows[picks["rich"]]
            result[c]["selection"][s] = {
                "expanded_J": rows[picks["expanded"]]["J"],
                "uniform_J": u["J"],
                "rich_J": r["J"],
                "predicted_gap_percent": round(100 * (1 - r["J"] / u["J"]), 5),
                "winner": r["id"],
                "uniform": u["id"],
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("extract", "prepare", "preview", "analyze", "execute")
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--sha")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--approved-gpu-and-clocks", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.action == "extract":
        print(encode(panel.extract(root)).decode())
        return
    if args.action == "prepare":
        data = json.loads(args.prior.read_bytes()) if args.prior else panel.fixture()
        print(panel.prepare(data, root))
        return
    frozen = load(root, args.sha)
    if args.action == "preview":
        result = summary(frozen, root)
    elif args.action == "execute":
        if not args.approved_gpu_and_clocks or args.build is None:
            parser.error("separate authorization and approved build required")
        result = run(frozen, root, args.build.resolve(), True)
    else:
        result = run(frozen, root, None, False)
    print(encode(result).decode())


if __name__ == "__main__":
    main()
