#!/usr/bin/env python3

"""Render dependency-free normalized SVG curves for each workload family."""

from __future__ import annotations

import csv
import html
from collections import defaultdict
from pathlib import Path


FAMILIES = {
    "gnn": ["gnn_spmm", "gnn_gemm"],
    "dlrm": ["dlrm_embedding", "dlrm_gemm"],
    "transformer": [
        "transformer_gemm",
        "transformer_softmax",
        "transformer_layernorm",
        "transformer_qk",
    ],
}


def plot(study: Path, family: str, stems: list[str]) -> None:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for stem in stems:
        with (study / f"{stem}_frequency.csv").open(newline="") as input_file:
            for row in csv.DictReader(input_file):
                grouped[row["operator_type"]].append(row)

    width, height = 900, 390
    left, top, panel_width, panel_height, gap = 70, 60, 350, 255, 65
    colors = ["#1976d2", "#d32f2f", "#388e3c", "#7b1fa2"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{width / 2}" y="27" text-anchor="middle" '
            f'font-family="sans-serif" font-size="18">{family.upper()} DVFS screening</text>'
        ),
    ]
    panels = [
        ("latency_median_ms", "Latency / latency at 210 MHz", "first"),
        ("energy_median_mj", "Energy / minimum energy", "minimum"),
    ]
    for panel_index, (field, label, normalization) in enumerate(panels):
        x0 = left + panel_index * (panel_width + gap)
        normalized_by_operator: dict[str, list[float]] = {}
        for operator, rows in grouped.items():
            ordered = sorted(rows, key=lambda row: int(row["frequency_mhz"]))
            values = [float(row[field]) for row in ordered]
            divisor = values[0] if normalization == "first" else min(values)
            normalized_by_operator[operator] = [value / divisor for value in values]
        y_max = max(1.05, 1.05 * max(max(values) for values in normalized_by_operator.values()))
        svg.extend(
            [
                f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{top + panel_height}" stroke="#333"/>',
                (
                    f'<line x1="{x0}" y1="{top + panel_height}" x2="{x0 + panel_width}" '
                    f'y2="{top + panel_height}" stroke="#333"/>'
                ),
                (
                    f'<text x="{x0 + panel_width / 2}" y="{top - 14}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="13">{html.escape(label)}</text>'
                ),
            ]
        )

        def x_position(frequency: int) -> float:
            return x0 + panel_width * (frequency - 210) / (2520 - 210)

        for tick in range(6):
            value = tick * y_max / 5
            y = top + panel_height * (y_max - value) / y_max
            svg.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + panel_width}" y2="{y}" stroke="#ddd"/>')
            svg.append(
                f'<text x="{x0 - 7}" y="{y + 4}" text-anchor="end" font-family="sans-serif" '
                f'font-size="9">{value:.2f}</text>'
            )
        for frequency in [210, 720, 1230, 1755, 2265, 2520]:
            x = x_position(frequency)
            svg.append(
                f'<text x="{x}" y="{top + panel_height + 17}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="9">{frequency}</text>'
            )
        for operator_index, (operator, rows) in enumerate(sorted(grouped.items())):
            ordered = sorted(rows, key=lambda row: int(row["frequency_mhz"]))
            normalized = normalized_by_operator[operator]
            points = " ".join(
                f'{x_position(int(row["frequency_mhz"])):.1f},'
                f'{top + panel_height * (y_max - value) / y_max:.1f}'
                for row, value in zip(ordered, normalized)
            )
            color = colors[operator_index]
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            if panel_index == 0:
                legend_y = top + 15 + operator_index * 18
                svg.append(
                    f'<line x1="{x0 + 150}" y1="{legend_y}" x2="{x0 + 170}" '
                    f'y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
                )
                svg.append(
                    f'<text x="{x0 + 175}" y="{legend_y + 4}" font-family="sans-serif" '
                    f'font-size="10">{html.escape(operator)}</text>'
                )
    svg.append("</svg>")
    (study / f"{family}_dvfs_curves.svg").write_text("\n".join(svg) + "\n")


def main() -> None:
    study = Path(__file__).resolve().parent.parent
    for family, stems in FAMILIES.items():
        plot(study, family, stems)


if __name__ == "__main__":
    main()
