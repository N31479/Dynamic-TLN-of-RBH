"""Check axial low-frequency scaling and sensitivity to the outer series order."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import sys

ROOT = Path(__file__).resolve().parent
TABLES = ROOT.parent / "tables"
FREQUENCIES = (.00025, .0005, .001, .002, .004)
TABLE_FREQUENCIES = FREQUENCIES[1:]
STANDARD_RADII = (10., 12., 14., 16.)
SHIFTED_RADII = (9., 11., 13., 15.)
RADIAL_ORDER = {"bardeen": 22, "hayward": 22, "fan_wang": 26}
LABELS = {"bardeen": "Bardeen", "hayward": "Hayward", "fan_wang": "Fan--Wang"}
CONTROLS = dict(horizon_offset=2e-6, rtol=2.3e-14, atol=2.3e-16)
FREQUENCY_POWERS = (4, 6, 8)


def evaluate(case):
    model, radial_order, omega_order, radii = case
    folder = "bardeen_axial" if model == "bardeen" else "hayward_fanwang_axial"
    sys.path.insert(0, str(ROOT / "metric_level" / folder / "codes"))
    options = dict(match_radii=radii, series_order=radial_order,
                   omega_order=omega_order, controls=CONTROLS)
    if model == "bardeen":
        from bardeen_axial_metric_solver import solve_ratio
        rows, _ = solve_ratio(.9, FREQUENCIES, **options)
    else:
        from rbh_axial_metric_solver import solve
        rows, _ = solve(model, .9, FREQUENCIES, **options)

    corrections = {r["omega_M"]: r["raw_delta_real"] for r in rows}
    ratio = corrections[.004] / corrections[.002]
    return [
        dict(model=model, ell_over_ell_ext=.9, series_order=radial_order,
             maximum_omega_power=2 * omega_order,
             match_radii=" ".join(f"{r:g}" for r in radii),
             omega_M=omega, delta_k_real=correction,
             delta_k_over_Momega2=correction / omega**2,
             ratio_0p004_over_0p002=ratio)
        for omega, correction in corrections.items()
    ]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_table():
    with (TABLES / "Axial_scaling_controls.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    radii = " ".join(f"{r:g}" for r in STANDARD_RADII)
    table = []
    for model, label in LABELS.items():
        values = {
            float(row["omega_M"]): float(row["delta_k_over_Momega2"])
            for row in rows if row["model"] == model and row["match_radii"] == radii
            and int(row["series_order"]) == RADIAL_ORDER[model]
            and int(row["maximum_omega_power"]) == 6
        }
        table.append({"geometry": label, **{
            f"scaled_delta_at_{omega:g}": values[omega] for omega in TABLE_FREQUENCIES
        }})
    write_csv(TABLES / "Table_10_axial_quadratic_scaling.csv", table)

    tex = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Axial $\Delta k_{2,-}/(M\omega)^2$ at $\ell/\ell_{\rm ext}=0.9$.",
        r"The outer frequency expansion is retained through $\omega^6$.}",
        r"\begin{tabular}{lrrrr}\hline",
        r"Geometry & $0.0005$ & $0.001$ & $0.002$ & $0.004$\\\hline",
    ]
    for row in table:
        label, *values = row.values()
        tex.append(" & ".join([label, *(f"{value:.3f}" for value in values)]) + r" \\")
    tex.extend([
        r"\hline", r"\end{tabular}", r"\par\medskip",
        r"\input{Table_10_axial_frequency_order_convergence.tex}", r"\end{table}",
    ])
    (TABLES / "Table_10_axial_quadratic_scaling.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )
    export_frequency_order_comparison(rows, radii)


def export_frequency_order_comparison(rows, radii):
    selected = {
        (row["model"], int(row["maximum_omega_power"]), float(row["omega_M"])): row
        for row in rows if row["match_radii"] == radii
        and int(row["series_order"]) == RADIAL_ORDER[row["model"]]
    }
    comparison = []
    for model, label in LABELS.items():
        for power in FREQUENCY_POWERS:
            low = selected[model, power, .002]
            high = selected[model, power, .004]
            comparison.append({
                "geometry": label,
                "radial_order": RADIAL_ORDER[model],
                "maximum_omega_power": power,
                "delta_k_at_0p002": float(low["delta_k_real"]),
                "delta_k_at_0p004": float(high["delta_k_real"]),
                "ratio_0p004_over_0p002": float(high["ratio_0p004_over_0p002"]),
            })
    write_csv(TABLES / "Table_10_axial_frequency_order_convergence.csv", comparison)

    tex = [
        r"\begin{tabular}{lcrrr}\hline",
        r"Geometry & Basis through & $10^6\Delta k_{2,-}^{\rm can}(0.002/M)$",
        r"& $10^6\Delta k_{2,-}^{\rm can}(0.004/M)$ & Ratio\\\hline",
    ]
    for row in comparison:
        label, _, power, low, high, ratio = row.values()
        tex.append(
            rf"{label} & $\omega^{power}$ & {1e6 * low:.4f} & {1e6 * high:.4f} & {ratio:.3f} \\"
        )
    tex.extend([r"\hline", r"\end{tabular}"])
    (TABLES / "Table_10_axial_frequency_order_convergence.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--export-only", action="store_true",
                        help="regenerate the table from the saved control runs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    if not args.export_only:
        cases = [(model, radial_order, 3, radii)
                 for model, radial_order in RADIAL_ORDER.items()
                 for radii in (STANDARD_RADII, SHIFTED_RADII)]
        cases.extend((model, order, power // 2, STANDARD_RADII)
                     for model, order in RADIAL_ORDER.items()
                     for power in FREQUENCY_POWERS if power != 6)
        cases.extend(("fan_wang", 22, frequency_order, STANDARD_RADII)
                     for frequency_order in (2, 3))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for group in pool.map(evaluate, cases) for row in group]
        TABLES.mkdir(exist_ok=True)
        write_csv(TABLES / "Axial_scaling_controls.csv", rows)
    export_table()


if __name__ == "__main__":
    main()
