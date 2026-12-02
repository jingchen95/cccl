#!/bin/bash
# private front-end compile of the operator profiler (no job, no GPU); usage: compile_lille.sh PROFILER_DIR OUTDIR
set -euo pipefail
P=$1; OUT=$2
H=$(cat "$P/src/operator_profiler.cu" "$P/src/build_sm80.sh" | shasum -a 256 | cut -c1-12)
R=/home/jchen/g5k/operator_profiler_20261112_$H
SSH=(ssh -T -o BatchMode=yes -o ConnectTimeout=20 -o ProxyJump=jchen@access.grid5000.fr jchen@lille.grid5000.fr)
mkdir -p "$OUT"; tar czf "$OUT/source.tar.gz" -C "$P/src" operator_profiler.cu build_sm80.sh
echo "remote=$R"
"${SSH[@]}" "test ! -e $R && mkdir -m 700 $R && echo created-private-dir"
scp -q -o BatchMode=yes -o ProxyJump=jchen@access.grid5000.fr "$OUT/source.tar.gz" "jchen@lille.grid5000.fr:$R/source.tar.gz"
"${SSH[@]}" "bash -l -s" > "$OUT/compile_remote.log" 2>&1 <<EOF || true
set -euo pipefail
cd $R && tar xzf source.tar.gz && module load cuda-toolkit/12.9.1
set +e; bash build_sm80.sh \$PWD/build-sm80; rc=\$?; set -e
echo compile_exit_code=\$rc; echo "\$rc" > compile_exit_code.txt
tail -40 build-sm80/compile.log
EOF
scp -q -r -o BatchMode=yes -o ProxyJump=jchen@access.grid5000.fr "jchen@lille.grid5000.fr:$R/build-sm80" "$OUT/returned_build" || echo "fetch failed"
cat "$OUT/compile_remote.log" | tail -45
