#!/usr/bin/env python3

"""Audit the exclusive Uranus mixed-workload screening results."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from analyze_profiles import FREQUENCIES, OPERATORS


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        return list(csv.DictReader(input_file))


def median(rows: list[dict[str, str]], kind: str, field: str) -> float:
    return statistics.median(float(row[field]) for row in rows if row["record_kind"] == kind)


def main() -> None:
    study = Path(__file__).resolve().parent.parent
    full = study / "results" / "exclusive_257108"
    worker_dir = full / "workers"
    raw_paths = sorted(worker_dir.glob("*.csv"))
    assert len(raw_paths) == 80, f"expected 80 raw CSVs, found {len(raw_paths)}"

    points: dict[tuple[str, int], list[dict[str, str]]] = {}
    exact_clock_points = 0
    for path in raw_paths:
        rows = read_csv(path)
        assert rows, f"empty raw file: {path}"
        operator = rows[0]["operator_type"]
        frequency = int(rows[0]["requested_clock_mhz"])
        key = (operator, frequency)
        assert key not in points, f"duplicate point: {key}"
        latency_rows = [row for row in rows if row["record_kind"] == "latency"]
        energy_rows = [row for row in rows if row["record_kind"] == "energy"]
        assert len(latency_rows) == 25
        assert len(energy_rows) == 5
        assert all(row["measurement_method"] == "CUDA_EVENT" for row in latency_rows)
        assert all(row["measurement_method"] == "NVML_TOTAL_ENERGY_BATCH" for row in energy_rows)
        assert all(int(row["observed_clock_min_mhz"]) > 0 for row in energy_rows)
        assert all(int(row["observed_clock_max_mhz"]) > 0 for row in energy_rows)
        if min(int(row["observed_clock_min_mhz"]) for row in energy_rows) == frequency and max(
            int(row["observed_clock_max_mhz"]) for row in energy_rows
        ) == frequency:
            exact_clock_points += 1
        points[key] = rows

    expected = {(operator, frequency) for operator in OPERATORS for frequency in FREQUENCIES}
    assert set(points) == expected, "operator/frequency grid is incomplete"

    stderr_paths = sorted(worker_dir.glob("*.stderr.log"))
    stdout_paths = sorted(worker_dir.glob("*.stdout.log"))
    assert len(stderr_paths) == 80 and all(path.stat().st_size == 0 for path in stderr_paths)
    assert len(stdout_paths) == 80
    assert all("MIXED_OPERATOR_PROFILE_PASS" in path.read_text() for path in stdout_paths)
    assert (full / "exclusive_status.txt").read_text().strip() == "EXCLUSIVE_SCREENING_PASS"
    allocation = (full / "allocation.txt").read_text()
    assert "slurm_job_gpus=0,1,2,3" in allocation
    assert "AllocTRES=cpu=128" in allocation
    assert "gres/gpu=4" in allocation
    assert "OverSubscribe=NO" in allocation
    assert not (full / "unexpected_processes_before.txt").exists()
    assert not (full / "unexpected_processes_after.txt").exists()

    for operator in OPERATORS:
        rows = read_csv(study / f"{operator.lower()}_frequency.csv")
        assert len(rows) == 10
        assert [int(row["frequency_mhz"]) for row in rows] == FREQUENCIES

    spot = study / "results" / "spotcheck_257109"
    assert (spot / "status.txt").read_text().strip() == "EXCLUSIVE_SPOTCHECK_PASS"
    spot_paths = sorted((spot / "workers").glob("*.csv"))
    assert len(spot_paths) == 8
    comparison_rows: list[dict[str, object]] = []
    for path in spot_paths:
        rows = read_csv(path)
        operator = rows[0]["operator_type"]
        frequency = int(rows[0]["requested_clock_mhz"])
        main_rows = points[(operator, frequency)]
        main_latency = median(main_rows, "latency", "latency_ms")
        spot_latency = median(rows, "latency", "latency_ms")
        main_energy = median(main_rows, "energy", "per_operation_energy_mj")
        spot_energy = median(rows, "energy", "per_operation_energy_mj")
        assert main_rows[0]["gpu_uuid"] != rows[0]["gpu_uuid"]
        comparison_rows.append(
            {
                "operator_type": operator,
                "frequency_mhz": frequency,
                "main_gpu_uuid": main_rows[0]["gpu_uuid"],
                "spot_gpu_uuid": rows[0]["gpu_uuid"],
                "latency_main_ms": main_latency,
                "latency_spot_ms": spot_latency,
                "latency_difference_percent": 100.0 * (spot_latency / main_latency - 1.0),
                "energy_main_mj": main_energy,
                "energy_spot_mj": spot_energy,
                "energy_difference_percent": 100.0 * (spot_energy / main_energy - 1.0),
            }
        )
    fields = list(comparison_rows[0])
    with (spot / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(comparison_rows, key=lambda row: str(row["operator_type"])))

    max_latency_difference = max(abs(float(row["latency_difference_percent"])) for row in comparison_rows)
    max_energy_difference = max(abs(float(row["energy_difference_percent"])) for row in comparison_rows)

    diagnostic = study / "results" / "clock_diagnostic_257115"
    assert (diagnostic / "status.txt").read_text().strip() == "EXCLUSIVE_CLOCK_DIAGNOSTIC_PASS"
    diagnostic_csvs = sorted((diagnostic / "workers").glob("*.csv"))
    diagnostic_stderr = sorted((diagnostic / "workers").glob("*.stderr.log"))
    assert len([path for path in diagnostic_csvs if not path.name.endswith(".telemetry.csv")]) == 17
    assert len([path for path in diagnostic_csvs if path.name.endswith(".telemetry.csv")]) == 17
    assert len(diagnostic_stderr) == 17 and all(path.stat().st_size == 0 for path in diagnostic_stderr)
    clock_diagnostic_rows = read_csv(study / "clock_diagnostic_summary.csv")
    assert len(clock_diagnostic_rows) == 17
    assert all(int(row["sw_thermal_active_samples"]) == 0 for row in clock_diagnostic_rows)
    assert all(int(row["hw_thermal_active_samples"]) == 0 for row in clock_diagnostic_rows)
    assert all(int(row["hw_power_brake_active_samples"]) == 0 for row in clock_diagnostic_rows)
    assert any(row["diagnosis"] == "SW_POWER_CAP" for row in clock_diagnostic_rows)
    audit = [
        "MIXED_WORKLOAD_DVFS_SCREENING_AUDIT_PASS",
        "authoritative_slurm_job=257108",
        "allocation=uranus_exclusive_4xL40S",
        "operator_frequency_points=80",
        "latency_samples_per_point=25",
        "energy_batches_per_point=5",
        "nonempty_stderr_logs=0",
        f"requested_observed_clock_exact_points={exact_clock_points}/80",
        "observed_clock_recorded_points=80/80",
        "opposite_gpu_spotcheck_job=257109",
        "opposite_gpu_spotchecks=8/8",
        f"max_opposite_gpu_latency_difference_percent={max_latency_difference:.3f}",
        f"max_opposite_gpu_energy_difference_percent={max_energy_difference:.3f}",
        "clock_diagnostic_job=257115",
        "clock_diagnostic_points=17/17",
        "clock_shortfall_cause=SW_POWER_CAP",
        "thermal_or_hardware_brake_samples=0",
    ]
    (study / "results" / "audit.txt").write_text("\n".join(audit) + "\n")
    print("\n".join(audit))


if __name__ == "__main__":
    main()
