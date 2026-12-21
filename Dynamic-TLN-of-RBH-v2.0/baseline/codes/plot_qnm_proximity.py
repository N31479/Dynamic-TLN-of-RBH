"""Generate the six manuscript QNM proximity figures from saved scan and ringdown data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_SYMBOLS = {"bardeen": "B", "hayward": "H", "fan_wang": "FW"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in list(row.items()):
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


def ratio_label(model: str) -> str:
    return rf"$\ell_{{{MODEL_SYMBOLS[model]}}}/\ell_{{\rm ext}}$"


def ratio_legend(model: str, value: float) -> str:
    symbol = MODEL_SYMBOLS[model]
    return rf"$\ell_{{{symbol}}}/\ell_{{\rm ext}}={value:.2f}$"


def save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}.png", dpi=320, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def qnm_plot_data(model: str, parity: str) -> tuple[list[dict], list[dict]]:
    if parity == "polar":
        broad = read_csv(
            ROOT / "codes" / "metric_level" / "hayward_fanwang_polar" /
            "results" / "all_models_broad_frequency.csv"
        )
        broad = [row for row in broad if row["model"] == model]
        if model == "bardeen":
            ringdown = read_csv(
                ROOT / "codes" / "metric_level" / "bardeen_polar_qnm_proximity" /
                "results" / "bardeen_polar_ringdown.csv"
            )
            for row in ringdown:
                row["ell_over_ell_ext"] = row["charge_ratio"]
                row["real_axis_peak_M"] = row["real_axis_peak_omega_M"]
        else:
            ringdown = read_csv(
                ROOT / "codes" / "metric_level" / "hayward_fanwang_polar" /
                "results" / "qnm_proximity.csv"
            )
            ringdown = [row for row in ringdown if row["model"] == model]
    else:
        if model == "bardeen":
            broad = []
            base = ROOT / "codes" / "metric_level" / "bardeen_axial" / "results"
            for ratio in (0.60, 0.90, 0.97):
                broad.extend(read_csv(base / f"bardeen_axial_broad_q{int(100 * ratio):03d}.csv"))
            ringdown = read_csv(base / "bardeen_axial_ringdown.csv")
        else:
            base = ROOT / "codes" / "metric_level" / "hayward_fanwang_axial" / "results"
            broad = [row for row in read_csv(base / "hayward_fanwang_axial_broad_response.csv")
                     if row["model"] == model]
            ringdown = [row for row in read_csv(base / "hayward_fanwang_axial_ringdown.csv")
                        if row["model"] == model]
    return broad, sorted(ringdown, key=lambda row: row["ell_over_ell_ext"])


def plot_qnm_proximity(model: str, parity: str, output_dir: Path) -> None:
    broad, ringdown = qnm_plot_data(model, parity)
    ratios = (0.60, 0.90, 0.97)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(ratios)))
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for color, ratio in zip(colors, ratios):
        selected = sorted(
            (row for row in broad
             if np.isclose(row["ell_over_ell_ext"], ratio)
             and int(row["strict_controls"]) == 0),
            key=lambda row: row["omega_M"],
        )
        axes[0].plot(
            [row["omega_M"] for row in selected],
            # The legacy column stores the magnitude of the direct response.
            [row["delta_Rgg_abs"] for row in selected],
            "o-", color=color, ms=2.8, lw=1.2, label=ratio_legend(model, ratio),
        )
        peak = next(row["real_axis_peak_M"] for row in ringdown
                    if np.isclose(row["ell_over_ell_ext"], ratio))
        axes[0].axvline(peak, color=color, alpha=0.25, lw=0.9)
    axes[0].set_xlabel(r"$M\omega$")
    axes[0].set_ylabel(rf"$|\mathcal{{R}}_{{gg}}^{{\rm {parity}}}|$")
    axes[0].set_title("Broad canonical response")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)

    positions = np.arange(len(ratios))
    axes[1].plot(positions, [row["real_axis_peak_M"] for row in ringdown],
                 "D-", label="real-axis maximum")
    axes[1].errorbar(
        positions, [row["ringdown_frequency_M"] for row in ringdown],
        yerr=[row["maximum_control_shift"] for row in ringdown],
        fmt="o-", capsize=3, label=f"{parity} ringdown frequency",
    )
    axes[1].set_xticks(positions, [f"{ratio:.2f}" for ratio in ratios])
    axes[1].set_xlabel(ratio_label(model))
    axes[1].set_ylabel(r"$M\omega$")
    axes[1].set_title("QNM proximity", color="black")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    save_figure(figure, output_dir, f"{model}_{parity}_qnm_proximity")



def main() -> None:
    output_dir = ROOT / "figures"
    with plt.rc_context({"pdf.fonttype": 42}):
        for model in MODEL_SYMBOLS:
            for parity in ("polar", "axial"):
                plot_qnm_proximity(model, parity, output_dir)
    print(f"QNM proximity plots: {output_dir}")


if __name__ == "__main__":
    main()
