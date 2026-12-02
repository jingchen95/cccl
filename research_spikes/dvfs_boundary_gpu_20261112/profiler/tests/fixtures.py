# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SYNTHETIC operator_profiler outputs in the binary's exact file formats, for CPU tests only (never a measurement).
make_profile() follows the C++ control flow: declared schedule, lock + settle outside windows, one warm-up, doubling pilot
until pilot_ms, ops/window = ceil(target / pilot per-op), fixed measured windows, cumulative NVML energy counter, clock
samples during measured windows, 64 output samples. make_dump() writes a --verify-only directory from given outputs."""
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import parse_profile  # noqa: E402
import reference_ops  # noqa: E402

PER_OP_MS_AT_1410 = {"spmm": 14.0, "gemm": 17.0, "init": 1.4}
POWER_W = {"spmm": 250.0, "gemm": 300.0, "init": 180.0}


def write_kv(path, values):
    Path(path).write_text("".join(f"{k}={v}\n" for k, v in values.items()))


def identity(rows, nnz, features, batch=0):
    return dict(reference_ops.IDENTITY, rows=rows, nnz_per_row=nnz, features=features, batch=batch,
                init_call=f"initialize_input<<<ceil(rows*features/256),256>>>;batch={batch}",
                profiler_source_sha256="f" * 64, gpu_ordinal=0, pci_bus="00000000:07:00.0", nvml_uuid="GPU-SYNTHETIC")


def make_profile(root, frequencies=(480, 495, 510), unlocked=False, unsupported=(), seed=7, windows=3, target_ms=2500.0,
                 pilot_ms=300.0, min_window_ms=1000.0, shape=(2097152, 16, 256), max_ops=1000000):
    root = Path(root)
    root.mkdir(parents=True)
    rows, nnz, features = shape
    command = (f"operator_profiler --output {root} --frequencies {','.join(map(str, frequencies))} --seed {seed} --windows {windows} "
               f"--target-window-ms {target_ms:g} --pilot-ms {pilot_ms:g} --min-window-ms {min_window_ms:g} --max-ops {max_ops}"
               + (" --unlocked" if unlocked else ""))
    (root / "command.txt").write_text(command + "\n")
    write_kv(root / "execution.txt", dict(schema_version=1, status="EXECUTION_COMPLETE", exit_code=0, mode="profile",
                                          units=parse_profile.EXECUTION["units"], per_op_rule=parse_profile.EXECUTION["per_op_rule"],
                                          scope="static locked points; not a frequency-attainment PASS; not numerical verification", detail=""))
    write_kv(root / "identity.txt", identity(rows, nnz, features))
    supported = [f for f in range(210, 1411, 15) if f not in unsupported]
    write_kv(root / "environment.txt", dict(device_name="SYNTHETIC A100", supported_graphics_clocks_mhz="".join(f"{f};" for f in supported),
                                            memory_clock_mhz=1215, seed=seed, windows=windows))
    points, ops, numbers = parse_profile.declared(command)
    sched = parse_profile.schedule(points, ops, seed)
    (root / "schedule.csv").write_text("index,point,requested_mhz,operator\n" + "".join(f"{i},{l},{m},{o}\n" for i, (l, m, o) in enumerate(sched)))
    wl = [",".join(parse_profile.WINDOW_HEADER)]
    ul = [",".join(parse_profile.UNIT_HEADER)]
    cl = ["unit,role,window,begin_ms,end_ms,graphics_mhz,sm_mhz"]
    ol = ["unit,operator,sample,index,value"]
    counter = [1_000_000_000]

    def window(i, label, mhz, op, role, w, ops, per_op):
        event = repr(per_op * ops)
        energy = int(round(POWER_W[op] * float(event)))
        e0 = counter[0]
        counter[0] += energy + 3
        n = int(float(event) // 10) if role == "measured" else 0
        wl.append(f"{i},{label},{mhz},{op},{role},{w},{ops},{event},{float(event) + 0.2!r},{e0},{e0 + energy},{energy},"
                  f"{float(event) / ops!r},{energy / ops!r},40,42,0,{n}")
        for k in range(n):
            cl.append(f"{i},{role},{w},{10.0 * k!r},{10.0 * k + 0.05!r},{mhz or 1410},{mhz or 1410}")
        return float(event)

    for i, (label, mhz, op) in enumerate(sched):
        if mhz and mhz in unsupported:
            ul.append(f"{i},{label},{mhz},{op},UNSUPPORTED_FREQUENCY,,,,,not in the supported list")
            continue
        per_op = PER_OP_MS_AT_1410[op] * 1410.0 / (mhz or 1410)
        window(i, label, mhz, op, "warmup", 0, 3, per_op)
        pilot_ops, p = 1, 0
        while True:
            event = window(i, label, mhz, op, "pilot", p, pilot_ops, per_op)
            last = event / pilot_ops
            if event >= pilot_ms or pilot_ops >= max_ops:
                break
            pilot_ops, p = min(max_ops, pilot_ops * 2), p + 1
        n_ops = min(max_ops, max(1, math.ceil(target_ms / last)))
        events = [window(i, label, mhz, op, "measured", w, n_ops, per_op) for w in range(windows)]
        status = "SHORT_WINDOW" if any(e < min_window_ms for e in events) else "MEASURED"
        ul.append(f"{i},{label},{mhz},{op},{status},1.5,100,{last!r},{n_ops},{'event window below min_window_ms' if status != 'MEASURED' else ''}")
        for s in range(64):
            ol.append(f"{i},{op},{s},{s * 7},{0.01 + 0.0001 * s!r}")
    for name, lines in (("windows.csv", wl), ("units.csv", ul), ("clock_samples.csv", cl), ("output_samples.csv", ol)):
        (root / name).write_text("\n".join(lines) + "\n")
    return root


def make_dump(root, rows, nnz, features, outputs, batch=0):
    """outputs: {operator: flat float list}; writes a --verify-only directory."""
    root = Path(root)
    root.mkdir(parents=True)
    write_kv(root / "execution.txt", dict(schema_version=1, status="EXECUTION_COMPLETE", exit_code=0, mode="verify-only", detail=""))
    write_kv(root / "identity.txt", identity(rows, nnz, features, batch))
    lines = ["operator,file,elements,warmup_ops"]
    for op, values in outputs.items():
        (root / f"output_{op}.f32").write_bytes(struct.pack(f"<{len(values)}f", *values))
        lines.append(f"{op},output_{op}.f32,{len(values)},3")
    (root / "dump.csv").write_text("\n".join(lines) + "\n")
    return root
