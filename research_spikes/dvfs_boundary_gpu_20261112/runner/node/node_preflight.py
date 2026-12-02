#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Allocated-node identity receipt. Default preview; --execute makes queries only.

The separate CUDA/NVML helper maps CUDA ordinals through PCI to UUID. This script
does not infer CUDA ordinals from nvidia-smi/NVML device index, run kernels, change
clocks, or submit jobs. Capacity observations are not workspace admission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess


ENVIRONMENT = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name}: integer >= {minimum} required")
    return value


def validate_probe(probe, gpus, required_clocks=(), expected_visible=4):
    integer(gpus, "gpus", 1)
    integer(expected_visible, "expected_visible", 1)
    if probe.get("query_status") != "GPU_IDENTITIES_OBSERVED" or probe.get("schema_version") != 1:
        raise ValueError("missing complete helper query identity")
    devices = probe.get("devices")
    if not isinstance(devices, list) or len(devices) != expected_visible or gpus > len(devices):
        raise ValueError("actual visible device count differs from the declared whole-node scope")
    if [d.get("cuda_index") for d in devices] != list(range(len(devices))):
        raise ValueError("CUDA device ordinals must be unique contiguous ordered observations")
    uuids, buses = set(), set()
    for device in devices:
        integer(device.get("cuda_index"), "cuda_index", 0)
        integer(device.get("nvml_index"), "nvml_index", 0)
        name = device.get("name", "")
        if (not isinstance(name, str) or not all(token in name for token in ("A100", "SXM4", "40GB"))
                or "MIG" in name or device.get("compute_major") != 8 or device.get("compute_minor") != 0):
            raise ValueError("this real campaign requires whole A100-SXM4-40GB devices")
        uuid, pci = device.get("uuid", ""), device.get("pci_bus_id", "")
        if not isinstance(uuid, str) or re.fullmatch(r"GPU-[a-zA-Z0-9-]+", uuid) is None:
            raise ValueError("invalid GPU UUID")
        if not isinstance(pci, str) or re.fullmatch(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", pci) is None:
            raise ValueError("invalid PCI bus identity")
        if uuid in uuids or pci.lower() in buses:
            raise ValueError("duplicate UUID or PCI identity")
        uuids.add(uuid)
        buses.add(pci.lower())
        total = integer(device.get("memory_total_bytes"), "memory_total_bytes", 1)
        cuda_total = integer(device.get("cuda_memory_total_bytes"), "cuda_memory_total_bytes", 1)
        free = integer(device.get("memory_free_bytes"), "memory_free_bytes", 0)
        if not 38 * (1 << 30) <= cuda_total <= total or free > cuda_total:
            raise ValueError("invalid memory byte values or incompatible A100 capacity")
        clocks = device.get("supported_graphics_clocks_mhz")
        if not isinstance(clocks, list) or not clocks or len(clocks) != len(set(clocks)):
            raise ValueError("missing/duplicate supported graphics clocks")
        for clock in clocks:
            integer(clock, "supported graphics clock", 1)
        for clock in required_clocks:
            if clock and clock not in clocks:
                raise ValueError(f"unsupported requested clock {clock} on CUDA device {device['cuda_index']}")
        if integer(device.get("sm_count"), "sm_count", 1) != 108:
            raise ValueError("full A100 SM allocation required")
        integer(device.get("power_limit_mw"), "power_limit_mw", 1)
    expected_pairs = {(a, b) for a in range(expected_visible) for b in range(expected_visible) if a != b}
    peers = probe.get("peer_access", [])
    pairs = [(p.get("src"), p.get("dst")) for p in peers]
    if len(pairs) != len(set(pairs)) or set(pairs) != expected_pairs:
        raise ValueError("incomplete or duplicate peer capability matrix")
    for row in peers:
        integer(row.get("src"), "peer source", 0)
        integer(row.get("dst"), "peer destination", 0)
        integer(row.get("can_access"), "peer capability", 0)
        if row["src"] < gpus and row["dst"] < gpus and row.get("can_access") != 1:
            raise ValueError("selected GPU pair lacks required peer capability")
    return devices[:gpus]


def make_receipt(probe, *, gpus, required_clocks, environment, hostname, valid_for_seconds, now=None, synthetic=False):
    selected = validate_probe(probe, gpus, required_clocks)
    integer(valid_for_seconds, "valid_for_seconds", 1)
    if valid_for_seconds > 8 * 3600:
        raise ValueError("node receipt validity is bounded to at most eight hours")
    job = environment.get("OAR_JOB_ID", "")
    if not synthetic and (not isinstance(job, str) or not job.isdecimal() or int(job) <= 0):
        raise ValueError("real node queries require an active OAR allocation environment")
    if not hostname or not isinstance(hostname, str):
        raise ValueError("hostname required")
    stamp = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        raise ValueError("timezone-aware UTC observation required")
    return {
        "schema_version": 1,
        "kind": "boundary_allocated_node",
        "status": "SYNTHETIC_ALLOCATED_NODE" if synthetic else "ALLOCATED_NODE_VERIFIED",
        "synthetic": synthetic,
        "allocation": {"scheduler": "oar", "job_id": str(job or "SYNTHETIC"), "hostname": hostname},
        "valid_from_utc": stamp.isoformat(),
        "valid_until_utc": (stamp + timedelta(seconds=valid_for_seconds)).isoformat(),
        # Unset visibility and an explicit empty visibility string have
        # different CUDA meanings. Preserve the observed state exactly.
        "environment": {key: environment.get(key) for key in ENVIRONMENT},
        "devices": selected,
        "observed_visible_device_count": len(probe["devices"]),
        "peer_access": probe["peer_access"],
        "required_clocks_mhz": sorted(set(required_clocks)),
        "memory_admission": "observed capacity only; driver must query actual workspace and free memory",
        "clock_changes": False,
        "gpu_kernels_executed": False,
        "formal_result": False,
    }


def check_binding(binding_path):
    path = Path(binding_path).resolve()
    document = json.loads(path.read_text())
    if document.get("kind") != "boundary_node_probe_build" or document.get("status") != "COMPILED_ONLY":
        raise ValueError("compiled node helper binding required")
    base = path.parent
    for field in ("binary", "source", "dependency_manifest"):
        row = document.get(field, {})
        file = base / row.get("path", "")
        if not file.is_file() or sha(file) != row.get("sha256"):
            raise ValueError(f"node helper {field} identity mismatch")
    if document["source"]["sha256"] != sha(Path(__file__).with_name("inspect_node.cpp")):
        raise ValueError("helper source differs from the reviewed node query implementation")
    dependencies = json.loads((base / document["dependency_manifest"]["path"]).read_text()).get("files", {})
    if not dependencies:
        raise ValueError("empty node helper compile dependency set")
    mapping = document.get("dependency_paths", {})
    if not isinstance(mapping, dict) or not set(mapping).issubset(dependencies):
        raise ValueError("unrecognised compile dependency mapping")
    for file, expected in dependencies.items():
        actual = base / mapping.get(file, file)
        if not actual.is_file() or sha(actual) != expected:
            raise ValueError(f"node helper dependency changed or missing: {file}")
    return base / document["binary"]["path"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--clocks", type=int, nargs="*", default=[])
    parser.add_argument("--valid-for-seconds", type=int, default=1800)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "PREVIEW_ONLY", "gpu_queries": False, "requires": "OAR allocation, compiled query helper binding, fresh output"}))
        return 0
    if args.binding is None or args.output is None or args.output.exists():
        raise ValueError("binding and fresh output path required")
    # Reject front-end/non-allocation use before initializing CUDA or NVML.
    job = os.environ.get("OAR_JOB_ID", "")
    if not job.isdecimal() or int(job) <= 0:
        raise ValueError("no active OAR allocation; no GPU query invoked")
    raw = args.output.with_suffix(args.output.suffix + ".probe.json")
    error = args.output.with_suffix(args.output.suffix + ".probe.stderr.txt")
    if raw.exists() or error.exists():
        raise FileExistsError("node evidence sidecars already exist")
    binary = check_binding(args.binding)
    completed = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(completed.stdout)
    error.write_text(completed.stderr)
    if completed.returncode:
        raise ValueError(f"node helper failed with exit {completed.returncode}; raw evidence retained")
    probe = json.loads(completed.stdout)
    document = make_receipt(probe, gpus=args.gpus, required_clocks=args.clocks, environment=os.environ,
                            hostname=socket.gethostname(), valid_for_seconds=args.valid_for_seconds)
    document["probe"] = {"path": str(raw.resolve()), "sha256": sha(raw), "exit_code": completed.returncode,
                         "binding_path": str(args.binding.resolve()), "binding_sha256": sha(args.binding)}
    # Fresh-create protects earlier evidence; a partial/failing query never gets VERIFIED.
    with args.output.open("x") as file:
        json.dump(document, file, indent=2)
        file.write("\n")
    print(json.dumps({"status": document["status"], "output": str(args.output), "devices": len(document["devices"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
