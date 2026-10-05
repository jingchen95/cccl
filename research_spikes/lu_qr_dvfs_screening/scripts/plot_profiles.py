#!/usr/bin/env python3

"""Render dependency-free SVG summaries of the screening curves."""

from __future__ import annotations

import csv
import html
import math
from collections import defaultdict
from pathlib import Path


def plot(input_path: Path, output_path: Path, title: str) -> None:
    with input_path.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["task_type"]].append(row)

    width, height = 1350, 390
    left, top, panel_width, panel_height, gap = 70, 65, 365, 255, 55
    fields = [
        ("latency_median_ms", "Median latency (ms)"),
        ("energy_median_mj", "Median energy / task (mJ)"),
        ("edp_mj_ms", "EDP (mJ ms)"),
    ]
    colors = ["#1976d2", "#d32f2f", "#388e3c", "#7b1fa2"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{width / 2}" y="27" text-anchor="middle" '
            f'font-family="sans-serif" font-size="18">{html.escape(title)}</text>'
        ),
    ]
    for panel, (field, label) in enumerate(fields):
        x0 = left + panel * (panel_width + gap)
        values = [float(row[field]) for row in rows]
        log_min, log_max = math.log10(min(values)), math.log10(max(values))

        def x_pos(frequency: int) -> float:
            return x0 + panel_width * (frequency - 210) / (2520 - 210)

        def y_pos(value: float) -> float:
            return top + panel_height * (log_max - math.log10(value)) / (log_max - log_min)

        svg.extend(
            [
                f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{top + panel_height}" stroke="#333"/>',
                (
                    f'<line x1="{x0}" y1="{top + panel_height}" x2="{x0 + panel_width}" '
                    f'y2="{top + panel_height}" stroke="#333"/>'
                ),
                (
                    f'<text x="{x0 + panel_width / 2}" y="{height - 18}" text-anchor="middle" '
                    'font-family="sans-serif" font-size="12">GPU core clock (MHz)</text>'
                ),
                (
                    f'<text x="{x0 + panel_width / 2}" y="{top - 15}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="13">{html.escape(label)} — log scale</text>'
                ),
            ]
        )
        for frequency in [210, 720, 1230, 1755, 2265, 2520]:
            x = x_pos(frequency)
            svg.append(
                f'<line x1="{x}" y1="{top + panel_height}" x2="{x}" '
                f'y2="{top + panel_height + 4}" stroke="#333"/>'
            )
            svg.append(
                f'<text x="{x}" y="{top + panel_height + 17}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="9">{frequency}</text>'
            )
        for task_index, (task, task_rows) in enumerate(sorted(grouped.items())):
            ordered = sorted(task_rows, key=lambda row: int(row["frequency_mhz"]))
            points = " ".join(
                f'{x_pos(int(row["frequency_mhz"])):.1f},{y_pos(float(row[field])):.1f}' for row in ordered
            )
            color = colors[task_index]
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            for row in ordered:
                svg.append(
                    f'<circle cx="{x_pos(int(row["frequency_mhz"])):.1f}" '
                    f'cy="{y_pos(float(row[field])):.1f}" r="2.5" fill="{color}"/>'
                )
            if panel == 0:
                legend_y = top + 15 + 18 * task_index
                svg.append(
                    f'<line x1="{x0 + 210}" y1="{legend_y}" x2="{x0 + 230}" '
                    f'y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
                )
                svg.append(
                    f'<text x="{x0 + 235}" y="{legend_y + 4}" font-family="sans-serif" '
                    f'font-size="10">{html.escape(task)}</text>'
                )
    svg.append("</svg>")
    output_path.write_text("\n".join(svg) + "\n")


def main() -> None:
    study = Path(__file__).resolve().parent.parent
    plot(study / "lu_task_frequency.csv", study / "lu_dvfs_curves.svg", "Tiled LU task-type DVFS screening")
    plot(study / "qr_task_frequency.csv", study / "qr_dvfs_curves.svg", "Tiled QR task-type DVFS screening")


if __name__ == "__main__":
    main()
