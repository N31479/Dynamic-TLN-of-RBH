"""Check sensitivity of the finite-frequency response to the horizon start."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import derive_all_static_tln as static

MODELS = ("bardeen", "hayward", "fan_wang")
PARITIES = ("polar", "axial")
RATIO = 0.99
FREQUENCY = 0.002
OFFSETS = (2e-6, 1e-6, 5e-7)


def correction(model, parity, offset, temporary):
    controls = dict(horizon_offset=offset, rtol=2e-12, atol=2e-14)
    radii = static.DEFAULT_MATCH_RADII
    frequencies = [FREQUENCY]
    if model == "bardeen" and parity == "polar":
        options = SimpleNamespace(
            mass=1., charge_ratio=RATIO, series_order=18, omega_order=2,
            log_order=5, match_radii=radii, frequencies=frequencies,
            output_dir=temporary, **controls,
        )
        return static.bp_solver.run(options)[0]["delta_k_real"]
    if parity == "polar":
        rows, _ = static.op_solver.solve(model, RATIO, frequencies, radii, **controls)
    elif model == "bardeen":
        rows, _ = static.ba_solver.solve_ratio(RATIO, frequencies, controls=controls)
    else:
        rows, _ = static.oa_solver.solve(model, RATIO, frequencies, controls=controls)
    return rows[0]["raw_delta_real"]


def main():
    rows = []
    with TemporaryDirectory() as directory:
        for model in MODELS:
            for parity in PARITIES:
                for offset in OFFSETS:
                    value = correction(model, parity, offset, Path(directory))
                    row = dict(model=model, parity=parity, ell_over_ell_ext=RATIO,
                               Momega=FREQUENCY, horizon_offset_over_M=offset,
                               delta_k_real=value)
                    rows.append(row)
                    print(row, flush=True)
    output = Path(__file__).resolve().parent / "results/near_extremal_dynamic_offset.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
