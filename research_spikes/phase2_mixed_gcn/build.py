# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Produce a private build directory. Never run the binary."""

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

from panel import BASE, HERE, bundle, digest, write

BASE_SHA = "358342a29ef0879884453f48abda6ddf7517dbd9e460064aeb390ccd606e73a7"


def stage(dest):
    if digest(BASE.read_bytes()) != BASE_SHA:
        raise ValueError("unexpected stream snapshot")
    dest.mkdir(parents=True)
    src = dest / "mixed.cu"
    src.write_bytes(BASE.read_bytes())
    subprocess.run(
        ["patch", "-s", "-F", "0", "-i", str(HERE / "driver.patch"), "mixed.cu"],
        cwd=dest,
        check=True,
    )
    root = HERE.parents[1]
    command = [
        "nvcc",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        "-arch=sm_80",
        "-O3",
        "-Xcompiler=-pthread",
    ]
    command += [
        "-I" + str(root / p)
        for p in ("cudax/include", "libcudacxx/include", "cub", "thrust")
    ]
    return command + [
        "mixed.cu",
        "-lcublas",
        "-lcusparse",
        "-lcuda",
        "-lnvidia-ml",
        "-o",
        "mixed",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    cmd = stage(args.dest)
    print(shlex.join(cmd))
    if args.compile:
        if not shutil.which("nvcc"):
            raise SystemExit("nvcc unavailable, source staged only")
        subprocess.run(cmd, cwd=args.dest, check=True)
        write(
            args.dest / "build.json",
            dict(
                identity=bundle(),
                cmd=cmd,
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True),
                source=digest((args.dest / "mixed.cu").read_bytes()),
                binary=digest((args.dest / "mixed").read_bytes()),
            ),
        )
