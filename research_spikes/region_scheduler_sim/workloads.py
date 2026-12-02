# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Task DAGs for the scheduler study."""

from __future__ import annotations

from model import DAG, Task


def gcn(batches=64, layers=3, spmm="spmm_n2m_d16_f256", gemm="gemm_m2m_k256_n256", rows=2097152, features=256,
        order="batch_major"):
    """Multi-batch GCN inference: per batch b and layer l, T = A_b H_l (SpMM) then H_{l+1} = T W (GEMM).
    Batches are independent; H_0 and A_b are initial inputs (resident where first used). Program
    order is the order a user would write it: batch-major (for b: for l) or layer-major."""
    nbytes = rows * features * 4
    tasks = []
    ids = {}
    pairs = [(b, l) for b in range(batches) for l in range(layers)] if order == "batch_major" else \
        [(b, l) for l in range(layers) for b in range(batches)]
    for b, l in pairs:
        h_in = ids.get(("gemm", b, l - 1), -1)
        sid = len(tasks)
        tasks.append(Task(sid, spmm, (h_in,), nbytes, (b, l), f"spmm[b{b},l{l}]"))
        ids[("spmm", b, l)] = sid
        gid = len(tasks)
        tasks.append(Task(gid, gemm, (sid,), nbytes, (b, l), f"gemm[b{b},l{l}]"))
        ids[("gemm", b, l)] = gid
    return DAG(tasks)


def gcn_for_shape(batches=64, layers=3, rows=2097152, nnz_per_row=16, features=256):
    """Fixed-width GCN matching planned_gcn_stf's --features and per-row rows/nnz columns.

    The measured kind names use Mi rows. Keep this explicit path separate from gcn() so existing
    callers and legacy plan exports retain their original defaults and representation.
    """
    if any(not isinstance(value, int) or value <= 0 for value in (batches, layers, rows, nnz_per_row, features)):
        raise ValueError("GCN batches, layers, rows, nnz_per_row and features must be positive integers")
    if rows % 1048576:
        raise ValueError("GCN measured profile names require a whole number of Mi rows")
    spmm = f"spmm_n{rows // 1048576}m_d{nnz_per_row}_f{features}"
    gemm = f"gemm_m{rows // 1048576}m_k{features}_n{features}"
    dag = gcn(batches, layers, spmm, gemm, rows, features)
    dag.gcn_shape = {"rows": rows, "nnz_per_row": nnz_per_row, "features": features,
                     "spmm_kind": spmm, "gemm_kind": gemm}
    return dag


def slot_assignment(dag, gpu_of, per_gpu=2):
    """Executor buffer slots as a real pipeline would allocate them: each GPU owns `per_gpu` slots and
    the batches whose first task it runs take them in turn. Returns batch -> slot id (gpu * per_gpu + i)."""
    first_gpu = {}
    for t in dag.tasks:
        b, l = t.group
        if l == 0 and t.kind.startswith("spmm") and b not in first_gpu:
            first_gpu[b] = gpu_of[t.id]
    counters = {}
    slot_of = {}
    for b in sorted(first_gpu):
        g = first_gpu[b]
        i = counters.get(g, 0)
        slot_of[b] = g * per_gpu + i % per_gpu
        counters[g] = i + 1
    return slot_of


def gcn_with_slots(dag, slots, layers):
    """The executor's buffer slots (planned_gcn_stf): batch b reuses the buffers of the previous batch
    on its slot, so SpMM(b, 0) also depends on GEMM(prev, layers-1) (write-after-read on the slot).
    `slots` is an int K (slot = b % K, the single-GPU pipeline) or a batch -> slot map."""
    slot_of = slots if isinstance(slots, dict) else {b: b % slots for b in {t.group[0] for t in dag.tasks}}
    by = {(t.group[0], t.group[1], t.kind.startswith("spmm")): t.id for t in dag.tasks}
    prev_on_slot, prev_batch = {}, {}
    for b in sorted(slot_of):
        prev_batch[b] = prev_on_slot.get(slot_of[b])
        prev_on_slot[slot_of[b]] = b
    tasks = []
    for t in dag.tasks:
        inputs = list(t.inputs)
        b, l = t.group
        if t.kind.startswith("spmm") and l == 0 and prev_batch.get(b) is not None:
            inputs.append(by[(prev_batch[b], layers - 1, False)])
        inputs = tuple(sorted(i for i in inputs if i >= 0)) or (-1,)
        tasks.append(Task(t.id, t.kind, inputs, t.out_bytes, t.group, t.label))
    out = DAG(tasks, dag.initial_bytes)
    out.slot_of = slot_of
    if hasattr(dag, "gcn_shape"):
        out.gcn_shape = dict(dag.gcn_shape)
    return out

def batch_of(task):
    return task.group[0]


def cholesky(workload_dir, tile=None):
    """Tiled Cholesky from cost_calibration/inputs/<name>/ (tasks.csv: id,symbol,type,inputs,outputs as
    tile ids; edges.csv: producer -> consumer). Task kind = f"{type}_{tile}" (curves from
    cholesky_phase3b/profiles). Output bytes = one FP64 tile. group = (iteration, 0) so the generic
    partition groups regions by kind and iteration."""
    import csv
    from pathlib import Path

    workload_dir = Path(workload_dir)
    if tile is None:
        tile = int(workload_dir.name.split("tile")[-1])
    with (workload_dir / "edges.csv").open(newline="") as stream:
        edge_rows = list(csv.DictReader(stream))
    edges = [(int(r["from"]), int(r["to"])) for r in edge_rows]
    preds = {}
    for a, b in edges:
        preds.setdefault(b, []).append(a)
    # per-edge objects (QR inputs: 'kind' data|order and the object ids on the edge) and per-object bytes (data.csv)
    edge_objects, object_bytes = None, {}
    if edge_rows and "kind" in edge_rows[0]:
        edge_objects = {(int(r["from"]), int(r["to"])): {int(o) for o in r["objects"].split(";") if o} for r in edge_rows}
        if (workload_dir / "data.csv").exists():
            with (workload_dir / "data.csv").open(newline="") as stream:
                object_bytes = {int(r["id"]): int(r["bytes"]) for r in csv.DictReader(stream)}
    tasks = []
    initial_bytes, seen_tiles, task_writes = {}, set(), {}
    with (workload_dir / "tasks.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            tid = int(r["id"])
            parts = r["symbol"].split("_")
            iteration = int(parts[-1])
            tasks.append(Task(tid, f"{r['type']}_{tile}", tuple(sorted(preds.get(tid, []))) or (-1,),
                              tile * tile * 8, (iteration, 0), r["symbol"]))
            # the first task that writes a tile reads its initial content (every tile is read-modify-write on first
            # touch): the executor stages that tile from the host inside this task's region, once per replay
            task_writes[tid] = {int(out) for out in r["outputs"].split(";") if out}
            for out in r["outputs"].split(";"):
                if out and out not in seen_tiles:
                    seen_tiles.add(out)
                    initial_bytes[tid] = initial_bytes.get(tid, 0) + tile * tile * 8
    return DAG(tasks, initial_bytes, edge_objects, object_bytes, task_writes)


def gcn_mixed(batches=64, layers=3, order="batch_major", seed=7):
    """Multi-graph GCN inference with graphs of different sizes mixed in one batch stream (the
    irregular-DAG case for slack reclamation). Shapes cycle through three measured sizes:
    1M nodes/16 nnz (~24 ms per layer at 1410), 2M/16 (~48 ms), 2M/32 (~74 ms)."""
    import random

    shapes = [("spmm_n1m_d16_f256", "gemm_m1m_k256_n256", 1048576),
              ("spmm_n2m_d16_f256", "gemm_m2m_k256_n256", 2097152),
              ("spmm_n2m_d32_f256", "gemm_m2m_k256_n256", 2097152)]
    rng = random.Random(seed)
    per_batch = [shapes[rng.randrange(len(shapes))] for _ in range(batches)]
    tasks, ids = [], {}
    pairs = [(b, l) for b in range(batches) for l in range(layers)] if order == "batch_major" else \
        [(b, l) for l in range(layers) for b in range(batches)]
    max_rows = max(r for _, _, r in shapes)
    for b, l in pairs:
        spmm, gemm, rows = per_batch[b]
        nbytes = max_rows * 256 * 4  # executor slot buffers are sized for the largest graph
        h_in = ids.get(("gemm", b, l - 1), -1)
        sid = len(tasks)
        tasks.append(Task(sid, spmm, (h_in,), nbytes, (b, l), f"{spmm}[b{b},l{l}]"))
        ids[("spmm", b, l)] = sid
        gid = len(tasks)
        tasks.append(Task(gid, gemm, (sid,), nbytes, (b, l), f"{gemm}[b{b},l{l}]"))
        ids[("gemm", b, l)] = gid
    return DAG(tasks)


def deft(dot_path, profile_csv, platform, device=0):
    """Import a DEFT benchmark: the CUDASTF DOT dump (nodes = tasks with their data accesses and
    sizes, edges = dependencies) plus DEFT's task profile (symbol, device, gpu_MHz, mem_MHz, time_ms,
    avg_power_W at ~155 clocks). Curves are registered on `platform.curves` under the DOT label.
    Task kind = DOT label; group = (region index R<i> or node index, 0) so that the user placement
    is round-robin by region (DEFT's natural placement)."""
    import csv
    import re
    from collections import defaultdict
    from pathlib import Path

    from model import Curve

    text = Path(dot_path).read_text()
    nodes = {}
    for m in re.finditer(r'"(NODE_\d+)"\s*\[[^\]]*label="([^"]*)"', text):
        node, label = m.group(1), m.group(2)
        lines = label.split("\\n")
        name = lines[0].strip()
        reads, writes = [], []
        for ln in lines[1:]:
            mm = re.match(r"\s*(\d+)\((read|write|rw)\)\((\d+)\)", ln)
            if mm:
                (writes if mm.group(2) in ("write", "rw") else reads).append((int(mm.group(1)), int(mm.group(3))))
        nodes[node] = (name, reads, writes)
    edges = [(a, b) for a, b in re.findall(r'"(NODE_\d+)"\s*->\s*"(NODE_\d+)"', text)]
    order = sorted(nodes, key=lambda n: int(n.split("_")[1]))
    # topological renumbering (DOT node numbers are creation order, which CUDASTF keeps topological)
    index = {n: i for i, n in enumerate(order)}
    preds = defaultdict(list)
    for a, b in edges:
        preds[index[b]].append(index[a])
        assert index[a] < index[b], f"edge {a}->{b} not topological"

    # profile: symbol -> {mhz: (time, energy)}; symbols are matched to DOT labels by the (R<i>, DIR<d>, Step<s>)
    # pattern when the names differ in the middle (DEFT inserts the work share, e.g. R1_Heavy_40pct)
    def key(name):
        m = re.match(r"(R\d+)_.*?(DIR\d+)_(Step\d+)", name)
        return (m.group(1), m.group(2), m.group(3)) if m else name

    prof = defaultdict(dict)
    with Path(profile_csv).open(newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < 6 or not row[1].strip().isdigit():
                continue
            if int(row[1]) != device:
                continue
            t, p = float(row[4]), float(row[5])
            prof[key(row[0])][int(row[2])] = (t, t * p)  # ms, mJ
    tasks = []
    for n in order:
        name, reads, writes = nodes[n]
        k = key(name)
        if k not in prof:
            # host-side synchronisation / bookkeeping nodes in DEFT's DOT (wait, task N, copy_vector): no GPU
            # kernel, modelled as a negligible task so that dependencies are kept
            if name not in platform.curves:
                platform.curves[name] = Curve(name, {f: (0.02, 0.0) for f in platform.grid})
        elif name not in platform.curves:
            platform.curves[name] = Curve(name, dict(prof[k]))
        out_bytes = sum(b for _, b in writes) or 1
        m = re.match(r"R(\d+)_", name)
        region = int(m.group(1)) if m else index[n]
        tasks.append(Task(index[n], name, tuple(sorted(preds[index[n]])) or (-1,), out_bytes, (region, 0), name))
    return DAG(tasks)


def from_executor(results_dir, kind_of, bytes_of=None, group_of=None):
    """Import a DAG exported by the planned executor (planned_mixed_dags / planned_cholesky):
    logical_tasks.csv (task_id, symbol) and logical_edges.csv (from_task, to_task). `kind_of(symbol)`
    maps a task symbol to a curve name (None = host-side/bookkeeping task, modelled as negligible);
    `bytes_of(symbol)` gives the task's output bytes (default 1); `group_of(symbol)` the partition group."""
    import csv
    from pathlib import Path

    d = Path(results_dir)
    with (d / "logical_tasks.csv").open(newline="") as stream:
        rows = sorted(({"id": int(r["task_id"]), "symbol": r["symbol"]} for r in csv.DictReader(stream)), key=lambda r: r["id"])
    preds = {}
    with (d / "logical_edges.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            preds.setdefault(int(r["to_task"]), []).append(int(r["from_task"]))
    # the executor's ids are creation order (topological); keep them
    tasks = []
    for r in rows:
        kind = kind_of(r["symbol"]) or "__host__"
        out = bytes_of(r["symbol"]) if bytes_of else 1
        grp = group_of(r["symbol"]) if group_of else (r["id"], 0)
        tasks.append(Task(r["id"], kind, tuple(sorted(preds.get(r["id"], []))) or (-1,), max(int(out), 1), grp, r["symbol"]))
    return DAG(tasks)


def dlrm_from_export(results_dir, platform, data_objects_csv=None):
    """DLRM DAG from an executor export with A100/H200 operator curves: embeddings -> DLRM_EMBEDDING,
    bottom/top MLP -> DLRM_GEMM; the interaction kernel and output/verify tasks have no measured curve
    yet and are modelled as negligible host-side steps (TODO: profile DLRM_INTERACTION)."""
    import csv
    from pathlib import Path

    from model import Curve

    sizes = {}
    if data_objects_csv and Path(data_objects_csv).exists():
        with Path(data_objects_csv).open(newline="") as stream:
            for r in csv.DictReader(stream):
                sizes[r["producer_task"]] = max(sizes.get(r["producer_task"], 0), int(r["shape_bytes"]))
    if "__host__" not in platform.curves:
        platform.curves["__host__"] = Curve("__host__", {f: (0.02, 0.0) for f in platform.grid})

    def kind_of(symbol):
        import re
        base = re.sub(r"_B\d+$", "", symbol)
        if base.startswith("DLRM_EMBEDDING") and "DLRM_EMBEDDING" in platform.curves:
            return "DLRM_EMBEDDING"
        if base in ("DLRM_BOTTOM_GEMM", "DLRM_TOP_GEMM") and "DLRM_GEMM" in platform.curves:
            return "DLRM_GEMM"
        return None

    def bytes_of(symbol):
        return sizes.get(symbol, 1)

    return from_executor(results_dir, kind_of, bytes_of)


TRANSFORMER_OPS = ("ln1", "qkv", "qk", "softmax", "pv", "out", "ln2", "ffn1", "ffn2")
# driver task -> profiled operator (operator_curves_g5k tf_2240772, platforms.a100) and what the driver's task contains
# beyond the profiled operator (cost gap, measured by the driver's --task-trace, absent from the curves)
TRANSFORMER_CURVE_OF = {"ln1": "TF_LAYERNORM", "qkv": "TF_QKV_GEMM", "qk": "TF_QK", "softmax": "TF_SOFTMAX", "pv": "TF_PV",
                        "out": "TF_OUT_GEMM", "ln2": "TF_LAYERNORM", "ffn1": "TF_FFN1_GEMM", "ffn2": "TF_FFN2_GEMM"}
TRANSFORMER_CURVE_GAP = {"qkv": "pack_heads kernel (3 x T x d floats copied) not in TF_QKV_GEMM",
                         "pv": "unpack_heads kernel (T x d floats copied) not in TF_PV"}


def transformer(gpu_of_block, d=4096, heads=32, seq=1024, sequences=4, micro_batches=4, layers=8, slots=2, math="tf32"):
    """Transformer forward of transformer_planned/INTERFACE.md: L blocks x M micro-batches, nine tasks per (block, micro-batch),
    program order micro-batch-major (for m: for l: for op), which is the driver's submission order and a topological order.
    Data edges follow the driver's logical data: x (T x d) chains the blocks of a micro-batch and is the only object that
    crosses GPUs; the intermediates live in the per-(GPU, slot) scratch buffers. Because the scratch buffers are shared by
    every block a GPU hosts and slot = m % slots, micro-batch m + slots may not start on a GPU before micro-batch m has left
    its buffers: edge ffn2(m, last block of the GPU) -> ln1(m + slots, first block of the GPU), the exact first hazard
    (write-after-write on h); the DAG therefore depends on the placement `gpu_of_block` (block -> GPU, fixed across
    micro-batches). The batch-reset input kernels (init, inside the timed window) have no curve and are not represented.
    Kinds are the curve names with the math suffix; task.group = (micro-batch, block); label = op[m,l]."""
    if sorted(gpu_of_block) != list(range(layers)):
        raise ValueError("gpu_of_block must place every block 0..layers-1")
    T = sequences * seq
    dh = d // heads
    n_td = T * d * 4
    out_bytes = {"ln1": n_td, "qkv": 3 * n_td, "qk": sequences * heads * seq * seq * 4, "softmax": sequences * heads * seq * seq * 4,
                 "pv": n_td, "out": n_td, "ln2": n_td, "ffn1": 4 * n_td, "ffn2": n_td}
    blocks_of_gpu = {}
    for l in range(layers):
        blocks_of_gpu.setdefault(gpu_of_block[l], []).append(l)
    ids, tasks = {}, []
    for m in range(micro_batches):
        for l in range(layers):
            prev = {}
            for op in TRANSFORMER_OPS:
                if op == "ln1":
                    inputs = [ids[("ffn2", m, l - 1)]] if l > 0 else [-1]
                    if m >= slots:
                        g = gpu_of_block[l]
                        if l == blocks_of_gpu[g][0]:
                            inputs.append(ids[("ffn2", m - slots, blocks_of_gpu[g][-1])])
                elif op == "qkv":
                    inputs = [prev["ln1"]]
                elif op == "qk":
                    inputs = [prev["qkv"]]
                elif op == "softmax":
                    inputs = [prev["qk"]]
                elif op == "pv":
                    inputs = [prev["softmax"], prev["qkv"]]
                elif op == "out":
                    inputs = [prev["pv"]] + ([ids[("ffn2", m, l - 1)]] if l > 0 else [])
                elif op == "ln2":
                    inputs = [prev["out"]]
                elif op == "ffn1":
                    inputs = [prev["ln2"]]
                else:  # ffn2 reads f and x (written by out)
                    inputs = [prev["ffn1"], prev["out"]]
                tid = len(tasks)
                tasks.append(Task(tid, f"{TRANSFORMER_CURVE_OF[op]}_{math}", tuple(inputs), out_bytes[op], (m, l), f"{op}[m{m},l{l}]"))
                ids[(op, m, l)] = tid
                prev[op] = tid
    dag = DAG(tasks)
    dag.transformer_shape = {"d": d, "heads": heads, "head_dim": dh, "seq": seq, "sequences": sequences, "tokens": T, "micro_batches": micro_batches,
                             "layers": layers, "slots": slots, "math": math, "x_bytes": n_td, "weights_bytes_per_block": 12 * d * d * 4}
    dag.gpu_of_block = dict(gpu_of_block)
    dag.slot_of = {m: m % slots for m in range(micro_batches)}
    dag.curve_gap = dict(TRANSFORMER_CURVE_GAP)
    return dag
