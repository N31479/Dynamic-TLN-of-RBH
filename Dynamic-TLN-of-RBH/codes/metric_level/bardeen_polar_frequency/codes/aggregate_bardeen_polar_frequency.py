from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FREQUENCIES = [0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006]
FREQUENCY_RATIOS = [0.5, 0.9, 0.97]


def direct_static_fit(ell_over_ell_ext: float) -> float:
    x = ell_over_ell_ext * 4.0 / (3.0 * math.sqrt(3.0))
    return (
        0.08022747739312462 * x**2
        + 10.76112455362971 * x**4
        - 0.14943707892554278 * x**6
        - 0.1809082206985172 * x**8
    )


def load(path: Path) -> dict[float, dict[str, str]]:
    return {float(row["omega_M"]): row for row in csv.DictReader(path.open())}


def main() -> None:
    schwarzschild = load(
        RESULTS / "bardeen_polar_metric_frequency_raw_schwarzschild_proxy.csv"
    )
    rows = []
    for ratio in FREQUENCY_RATIOS:
        tag = f"q{int(round(100 * ratio)):03d}"
        rbh = load(RESULTS / f"bardeen_polar_metric_frequency_raw_{tag}.csv")
        static = direct_static_fit(ratio)
        rows.append(
            {
                "ell_over_ell_ext": ratio,
                "omega_M": 0.0,
                "k_static": static,
                "metric_ratio_real": float("nan"),
                "metric_ratio_imag": 0.0,
                "metric_ratio_static_real": float("nan"),
                "metric_ratio_static_imag": 0.0,
                "schwarzschild_metric_ratio_real": float("nan"),
                "schwarzschild_metric_ratio_imag": 0.0,
                "metric_ratio_excess_real": 0.0,
                "metric_ratio_excess_imag": 0.0,
                "delta_k_real": 0.0,
                "delta_k_imag": 0.0,
                "k_dynamic_real": static,
                "k_dynamic_imag": 0.0,
                "window_fit_rms": 0.0,
                "window_max_residual": 0.0,
            }
        )
        for omega in FREQUENCIES:
            r = rbh[omega]
            s = schwarzschild[omega]
            delta_real = float(r["delta_k_real"]) - float(s["delta_k_real"])
            delta_imag = float(r["delta_k_imag"]) - float(s["delta_k_imag"])
            rows.append(
                {
                    "ell_over_ell_ext": ratio,
                    "omega_M": omega,
                    "k_static": static,
                    "metric_ratio_real": float(r["metric_ratio_real"]),
                    "metric_ratio_imag": float(r["metric_ratio_imag"]),
                    "metric_ratio_static_real": float(r["metric_ratio_static_real"]),
                    "metric_ratio_static_imag": float(r["metric_ratio_static_imag"]),
                    "schwarzschild_metric_ratio_real": float(s["metric_ratio_real"]),
                    "schwarzschild_metric_ratio_imag": float(s["metric_ratio_imag"]),
                    "metric_ratio_excess_real": delta_real,
                    "metric_ratio_excess_imag": delta_imag,
                    "delta_k_real": delta_real,
                    "delta_k_imag": delta_imag,
                    "k_dynamic_real": static + delta_real,
                    "k_dynamic_imag": delta_imag,
                    "window_fit_rms": math.hypot(
                        float(r["window_fit_rms"]), float(s["window_fit_rms"])
                    ),
                    "window_max_residual": math.hypot(
                        float(r["window_max_residual"]),
                        float(s["window_max_residual"]),
                    ),
                }
            )

    output = RESULTS / "bardeen_polar_metric_frequency_scan.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "definition": "Raw reconstructed metric ratio stored separately; the dynamical response equals the direct static Bardeen polar result minus the RBH metric-ratio change plus the equal-frequency Schwarzschild metric-ratio change.",
        "polar_love_normalization": "k20_polar=-(C_response/C_source)/M^5",
        "frequency_scan_ratios": FREQUENCY_RATIOS,
        "quantitative_max_Momega": 0.004,
        "edge_diagnostic_Momega": 0.006,
        "rows": len(rows),
    }
    (RESULTS / "bardeen_polar_metric_frequency_scan_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    lines = []
    for ratio, marker in zip(FREQUENCY_RATIOS, ["o", "s", "^"]):
        subset = sorted(
            [row for row in rows if abs(row["ell_over_ell_ext"] - ratio) < 1.0e-12],
            key=lambda row: row["omega_M"],
        )
        omega = [row["omega_M"] for row in subset]
        value = [row["k_dynamic_real"] for row in subset]
        static = [row["k_static"] for row in subset]
        line, = axis.plot(
            omega,
            value,
            marker=marker,
            markersize=3.8,
            linewidth=1.3,
            label=rf"$\ell/\ell_{{\rm ext}}={ratio:.2f}$",
        )
        lines.append((line, omega, value, static))
    axis.set_xlabel(r"$M\omega$")
    axis.set_ylabel(r"$\mathrm{Re}\,k_{20}^{\rm polar}(\omega)$")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="center right")
    inset = inset_axes(
        axis,
        width="48%",
        height="43%",
        loc="lower left",
        bbox_to_anchor=(0.08, 0.08, 1, 1),
        bbox_transform=axis.transAxes,
        borderpad=0.8,
    )
    for line, omega, value, static in lines:
        inset.plot(
            omega,
            [1.0e4 * (v - s) for v, s in zip(value, static)],
            marker=line.get_marker(),
            markersize=2.8,
            linewidth=1.0,
            color=line.get_color(),
        )
    inset.set_xlabel(r"$M\omega$")
    inset.set_ylabel(r"$10^4[k(\omega)-k(0)]$")
    inset.tick_params(labelsize=7)
    inset.grid(alpha=0.22)
    figure.tight_layout()
    figure.savefig(FIGURES / "bardeen_polar_metric_dynamic_tln_vs_frequency.png", dpi=320)
    figure.savefig(FIGURES / "bardeen_polar_metric_dynamic_tln_vs_frequency.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
