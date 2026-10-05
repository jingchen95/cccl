#!/usr/bin/env python3

"""Audit the retained LU/QR DVFS screening measurements."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path


FREQUENCIES = [210, 465, 720, 975, 1230, 1500, 1755, 2010, 2265, 2520]
TASKS = ["LU_GETRF", "LU_TRSM", "LU_GEMM", "QR_GEQRF", "QR_ORMQR"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        return list(csv.DictReader(input_file))


def median(rows: list[dict[str, str]], kind: str, field: str) -> float:
    return statistics.median(float(row[field]) for row in rows if row["record_kind"] == kind)


def main() -> None:
    study = Path(__file__).resolve().parent.parent
    worker_dir = study / "results" / "full" / "workers"
    raw_paths = sorted(worker_dir.glob("*.csv"))
    assert len(raw_paths) == 50, f"expected 50 raw CSVs, found {len(raw_paths)}"

    points: dict[tuple[str, int], tuple[Path, list[dict[str, str]]]] = {}
    uuids: set[str] = set()
    for path in raw_paths:
        rows = read_csv(path)
        assert rows, f"empty raw file: {path}"
        task = rows[0]["task_type"]
        frequency = int(rows[0]["requested_clock_mhz"])
        key = (task, frequency)
        assert key not in points, f"duplicate point: {key}"
        assert len([row for row in rows if row["record_kind"] == "latency"]) == 25
        energy_rows = [row for row in rows if row["record_kind"] == "energy"]
        assert len(energy_rows) == 5
        assert all(int(row["tile_size"]) == 1024 for row in rows)
        assert all(int(row["observed_clock_min_mhz"]) == frequency for row in energy_rows)
        assert all(int(row["observed_clock_max_mhz"]) == frequency for row in energy_rows)
        assert all(row["measurement_method"] == "NVML_TOTAL_ENERGY_BATCH" for row in energy_rows)
        assert all(row["measurement_method"] == "CUDA_EVENT" for row in rows if row["record_kind"] == "latency")
        uuids.update(row["gpu_uuid"] for row in rows)
        points[key] = (path, rows)

    expected = {(task, frequency) for task in TASKS for frequency in FREQUENCIES}
    assert set(points) == expected, "task/frequency grid is incomplete"
    assert len(uuids) == 2, f"expected two L40S UUIDs, found {sorted(uuids)}"

    stderr_paths = sorted(worker_dir.glob("*.stderr.log"))
    stdout_paths = sorted(worker_dir.glob("*.stdout.log"))
    assert len(stderr_paths) == 50 and all(path.stat().st_size == 0 for path in stderr_paths)
    assert len(stdout_paths) == 50
    assert all("LU_QR_TASK_PROFILE_PASS" in path.read_text() for path in stdout_paths)

    capture_rows = read_csv(study / "results" / "capture" / "status.csv")
    capture_1024 = {row["task"]: row["status"] for row in capture_rows if row["tile_size"] == "1024"}
    assert capture_1024 == {task: "PASS" for task in TASKS}

    spot_dir = study / "results" / "device_spotcheck_2010"
    spot_rows: list[dict[str, object]] = []
    for spot_path in sorted(spot_dir.glob("*.csv")):
        if spot_path.name == "summary.csv":
            continue
        rows = read_csv(spot_path)
        task = rows[0]["task_type"]
        _, main_rows = points[(task, 2010)]
        main_latency = median(main_rows, "latency", "latency_ms")
        spot_latency = median(rows, "latency", "latency_ms")
        main_energy = median(main_rows, "energy", "per_task_energy_mj")
        spot_energy = median(rows, "energy", "per_task_energy_mj")
        main_uuid = main_rows[0]["gpu_uuid"]
        spot_uuid = rows[0]["gpu_uuid"]
        assert main_uuid != spot_uuid
        energy_rows = [row for row in rows if row["record_kind"] == "energy"]
        assert all(int(row["observed_clock_min_mhz"]) == 2010 for row in energy_rows)
        assert all(int(row["observed_clock_max_mhz"]) == 2010 for row in energy_rows)
        spot_rows.append(
            {
                "task_type": task,
                "main_gpu_uuid": main_uuid,
                "spot_gpu_uuid": spot_uuid,
                "latency_main_ms": main_latency,
                "latency_spot_ms": spot_latency,
                "latency_difference_percent": 100.0 * (spot_latency / main_latency - 1.0),
                "energy_main_mj": main_energy,
                "energy_spot_mj": spot_energy,
                "energy_difference_percent": 100.0 * (spot_energy / main_energy - 1.0),
                "observed_clock_match": "true",
            }
        )
    assert len(spot_rows) == 5

    fields = list(spot_rows[0])
    with (spot_dir / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(spot_rows, key=lambda row: str(row["task_type"])))

    max_latency_difference = max(abs(float(row["latency_difference_percent"])) for row in spot_rows)
    max_energy_difference = max(abs(float(row["energy_difference_percent"])) for row in spot_rows)
    audit = [
        "LU_QR_DVFS_SCREENING_AUDIT_PASS",
        "task_frequency_points=50",
        "latency_samples_per_point=25",
        "energy_batches_per_point=5",
        "tile_size=1024",
        "capture_compatible_tasks_at_1024=5/5",
        "requested_observed_clock_matches=50/50",
        "nonempty_stderr_logs=0",
        f"gpu_uuids={';'.join(sorted(uuids))}",
        "opposite_gpu_spotchecks=5/5",
        f"max_opposite_gpu_latency_difference_percent={max_latency_difference:.3f}",
        f"max_opposite_gpu_energy_difference_percent={max_energy_difference:.3f}",
    ]
    (study / "results" / "audit.txt").write_text("\n".join(audit) + "\n")
    print("\n".join(audit))


if __name__ == "__main__":
    main()
