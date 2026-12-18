"""Build the application tables from aggregate CSV results only."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = dict(
    beta="Beta", log_cap="Size", bm="Book-to-market", mom="Momentum", rev="Reversal"
)
MODELS = ["FM-t", "FM-NW(6)", "Firm(6)", "FM-NW(39)", "Firm(39)", "CL-2 (WLS)"]
HEADINGS = ["FM-t", "FM-NW (6)", "Firm (6)", "FM-NW (39)", "Firm (39)", "CL-2"]


def load(name):
    with (HERE / f"{name}.csv").open() as stream:
        return [
            dict(row, signal="bm" if row["signal"] == "bm_control" else row["signal"])
            for row in csv.DictReader(stream)
        ]


def monthly(name):
    return {r["signal"]: r for r in load(name)}


def rejection_rates(name):
    return {(r["signal"], int(r.get("block", 0)), r["method"]): r for r in load(name)}


def markdown(columns, rows):
    def line(elements):
        return "| " + " | ".join(elements) + " |"

    return "\n".join(
        [
            line(columns),
            line([":---"] + ["---:"] * (len(columns) - 1)),
            *map(line, rows),
        ]
    )


def tables():
    simple = monthly("bem_monthly")
    joint = monthly("bem_joint")
    calibrated = rejection_rates("bem_simulation")
    placebos = [rejection_rates(name) for name in ("bem_placebo", "bem_joint_placebo")]
    correlations = []
    stats = []
    sim = []
    blocks = []
    for key, label in LABELS.items():
        s, j = simple[key], joint[key]
        correlations.append(
            [
                label,
                f"{int(s['n']) / 594:,.0f}",
                *[
                    f"{float(s['rho_' + field]):.3f}"
                    for field in ("x", "y", "e", "q", "b")
                ],
                f"{float(j['rho_b']):.3f}",
            ]
        )
        stats.append(
            [
                label,
                *[
                    f"{float(r['t_' + m]):.2f}"
                    for r in (s, j)
                    for m in ("FM-t", "FM-NW(6)", "Firm(6)", "CL-2 (WLS)")
                ],
            ]
        )
        sim.append(
            [
                label,
                f"{float(calibrated[key, 0, 'FM-t']['mean_rho_b']):.3f}",
                *[f"{float(calibrated[key, 0, m]['t05']):.2%}" for m in MODELS],
            ]
        )
    for fit, table in zip(["Single", "Joint"], placebos, strict=True):
        for key, label in LABELS.items():
            blocks.append(
                [
                    label,
                    fit,
                    *[f"{float(table[key, 12, m]['t05']):.2%}" for m in MODELS],
                ]
            )
    return [
        markdown(
            [
                "Characteristic",
                "Stocks",
                "X",
                "Return",
                "Residual",
                "Score",
                "Slope",
                "Joint slope",
            ],
            correlations,
        ),
        markdown(
            [
                "Characteristic",
                "FM-t",
                "NW",
                "Firm",
                "CL-2",
                "Joint FM-t",
                "Joint NW",
                "Joint firm",
                "Joint CL-2",
            ],
            stats,
        ),
        markdown(["Calibration", "Slope AR", *HEADINGS], sim),
        markdown(["Characteristic", "Model", *HEADINGS], blocks),
    ]


if __name__ == "__main__":
    print("\n\n".join(tables()))
