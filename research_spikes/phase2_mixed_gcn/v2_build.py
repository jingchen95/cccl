# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Stage or compile only. Do not initialize CUDA or run an application."""

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

import build
from panel import HERE, digest, write
from v2_panel import V, identity

BASE_SOURCE = "402b7e074acf5572f883e9468a2c68ccacf835f42d6dc6b489824c9f0cc33572"


def amend(source):
    if digest(source.encode()) != BASE_SOURCE:
        raise ValueError("unrecognized v1 translation unit")

    def insert(marker, text):
        nonlocal source
        if source.count(marker) != 1:
            raise ValueError(marker)
        source = source.replace(marker, text + marker)

    insert("  bool trace = false;", "  bool profile_check = false;\n")
    insert(
        '    else if (a == "--trace")',
        '    else if (a == "--profile-check") o.profile_check = true;\n',
    )
    insert(
        "run_result replay(const options&", (HERE / "v2_gate.cuh").read_text() + "\n"
    )
    insert(
        "    for (int w = 0; w < o.warmup; ++w)",
        "    if (o.profile_check) for (unsigned int f : {1410U, 1005U}) profile_check(o, gpus.at(0), buf, nvml, f);\n",
    )
    return source


def stage(dest):
    cmd = build.stage(dest)
    src = dest / "mixed.cu"
    src.write_text(amend(src.read_text()))
    return cmd


def check_headers():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=HERE.parents[1], text=True
        ).strip()

    dirs = ["cudax/include", "libcudacxx/include", "cub", "thrust"]
    pinned = git("rev-parse", "--verify", V["checkpoint"] + "^{commit}")
    if (
        pinned != V["checkpoint"]
        or git("diff", "--name-only", pinned, "--", *dirs)
        or git("ls-files", "--others", "--", *dirs)
    ):
        raise ValueError("use a clean checkout with pinned CCCL headers")
    return pinned


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    cmd = stage(args.dest)
    print(shlex.join(cmd))
    if args.compile:
        pinned = check_headers()
        if not shutil.which("nvcc"):
            raise SystemExit("nvcc unavailable, source staged only")
        subprocess.run(cmd, cwd=args.dest, check=True)
        write(
            args.dest / "build_v2.json",
            dict(
                identity=identity(),
                checkpoint=pinned,
                cmd=cmd,
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True),
                source=digest((args.dest / "mixed.cu").read_bytes()),
                binary=digest((args.dest / "mixed").read_bytes()),
            ),
        )
