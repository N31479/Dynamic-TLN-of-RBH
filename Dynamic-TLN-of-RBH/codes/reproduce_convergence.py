"""Recompute the static and near-extremal convergence tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import json

import numpy as np
from scipy.integrate import solve_ivp

import check_near_extremal_dynamic as dynamic
import derive_all_static_tln as static

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "codes/results"
TABLES = ROOT / "tables"
SMALL_RATIOS = (0, .0025, .005, .01, .02, .03, .04, .06, .08, .10)
FIT_INTERVALS = ((.0025, .06), (.005, .08), (.01, .10))
RADIAL_CASES = ((12, 20), (12, 50), (26, 20), (26, 30))
STATIC_CONTROLS = dict(rtol=2e-12, atol=2e-14)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_charge(rows, lower, upper, degree):
    selected = [row for row in rows if lower <= row["ell_over_ell_ext"] <= upper]
    u = np.array([row["ell_over_M"] ** 2 for row in selected])
    y = np.array([row["k2_static_direct"] for row in selected])
    design = np.column_stack([u ** power for power in range(degree + 1)])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return dict(zip(("b0", "a2", "a4", "a6"), map(float, coefficients)))


def small_charge_case(case):
    (order, radii, offset, rtol, atol), ratio = case
    return static.derive_one("bardeen", "polar", ratio, order, 6,
                             match_radii=radii, horizon_offset=offset, rtol=rtol, atol=atol)


def outer_boundary_case(ratio):
    charge = ratio * static.master.extremal_charge("bardeen", 1.0)
    model = static.master.build_model("bardeen", charge, 1.0)
    modes = static.bp_basis.build_modes(charge, 26, 0, 6)
    identity = np.eye(2)
    source, response, local = static._metric_coefficients(
        "bardeen", "polar", charge, modes, (identity, identity)
    )
    exponent, series = modes[0]
    metric = static._polar_metric_series(
        "bardeen", 1.0, charge, static._field_series((exponent, series), 0, 12),
        static._field_series((exponent, series), 1, 12)
    )
    response_polynomial = metric.get(6, ())
    log_coefficient = -0.5 * response_polynomial[1].real / source if len(response_polynomial) > 1 else 0.0
    match_radius = 8.0
    horizon = np.vstack(static.bp_solver.horizon_basis(
        model, 0.0, match_radius, horizon_offset=2e-7, rtol=2e-13, atol=2e-15
    )).real

    def rhs(radius, state):
        values, derivatives = np.split(state.reshape(4, 4), 2)
        potential = static.master.potential_matrix(model, "polar", radius, 2)
        second = (potential @ values - float(model.fp(radius)) * derivatives) / float(model.f(radius))
        return np.vstack((derivatives, second)).ravel()

    rows = []
    for order, radius in RADIAL_CASES:
        values, derivatives = zip(*(static.bp_basis.evaluate_dynamic_mode(
            coefficients[:, :order + 1], exponent, 0.0, [radius]
        ) for exponent, coefficients in modes))
        initial = np.vstack((np.array(values)[:, 0, :].T, np.array(derivatives)[:, 0, :].T)).real
        scale = np.linalg.norm(initial, axis=0)
        solution = solve_ivp(rhs, (radius, match_radius), (initial / scale).ravel(),
                             method="DOP853", rtol=2.3e-14, atol=2e-16, max_step=.5)
        if not solution.success:
            raise RuntimeError(solution.message)
        exterior = solution.y[:, -1].reshape(4, 4)
        coefficients = np.linalg.solve(exterior, horizon) / scale[:, None]
        weights = np.linalg.solve(coefficients[:2], [1.0, 0.0])
        love = -(coefficients[2] @ weights * response / source + local)
        rows.append(dict(series_order=order, r_out_over_M=radius,
                         ell_over_ell_ext=ratio, ell_over_M=charge, k2_static_direct=love,
                         log_coefficient=log_coefficient,
                         expected_log_coefficient=8/5 * charge**2 + 2 * charge**4))
    print(f"Bardeen polar two-sided matching: ratio {ratio:g}", flush=True)
    return rows


def extremal_case(case):
    model, parity, offset = case
    rows = [static.derive_one(model, parity, ratio, 24, 6, horizon_offset=offset,
                              **STATIC_CONTROLS) for ratio in (.95, .98, .99)]
    with TemporaryDirectory() as directory:
        correction = dynamic.correction(model, parity, offset, Path(directory))
    result = dict(model=model, parity=parity, ell_over_ell_ext=dynamic.RATIO,
                  Momega=dynamic.FREQUENCY, horizon_offset_over_M=offset, delta_k_real=correction)
    print(f"Near-extremal {model} {parity}: horizon offset {offset:g}", flush=True)
    return rows, result


def small_charge_summary(scans, outer_rows):
    names = ("order24", "order26_tight", "order24_shifted_window")
    samples = [dict(scan=name, **row) for name, scan in zip(names, scans, strict=True) for row in scan]
    write_csv(RESULTS / "bardeen_polar_small_charge.csv", samples)
    fits = []
    for name, scan in zip(names[:2], scans[:2], strict=True):
        for lower, upper in FIT_INTERVALS:
            for degree in (2, 3):
                fits.append(dict(scan=name, lower_ratio=lower, upper_ratio=upper, degree_in_u=degree,
                                 **fit_charge(scan, lower, upper, degree)))
    for row in fits:
        row.setdefault("a6", "")
    write_csv(TABLES / "Bardeen_polar_small_charge_fits.csv", fits)

    derivative_rows = []
    for name, scan in zip((names[0], names[2]), (scans[0], scans[2]), strict=True):
        by_ratio = {row["ell_over_ell_ext"]: row for row in scan}
        baseline = by_ratio[0]["k2_static_direct"]
        slopes = [(by_ratio[r]["k2_static_direct"] - baseline) / by_ratio[r]["ell_over_M"] ** 2
                  for r in (.01, .02)]
        derivative_rows.append(dict(scan=name, numerical_zero_charge_response=baseline,
                                    a2=(4 * slopes[0] - slopes[1]) / 3))
    write_csv(TABLES / "Bardeen_polar_zero_charge_derivative.csv", derivative_rows)

    write_csv(RESULTS / "bardeen_polar_outer_boundary_samples.csv", outer_rows)
    radial = [dict(series_order=order, r_out_over_M=radius,
                   **fit_charge([row for row in outer_rows
                                 if (row["series_order"], row["r_out_over_M"]) == (order, radius)],
                                .0025, .06, 3))
              for order, radius in RADIAL_CASES]
    write_csv(TABLES / "Bardeen_polar_radial_convergence.csv", radial)
    return fits, derivative_rows, radial


def extremal_summary(static_rows, dynamic_rows):
    write_csv(RESULTS / "near_extremal_static_offset.csv", static_rows)
    write_csv(RESULTS / "near_extremal_dynamic_offset.csv", dynamic_rows)
    polynomials = json.loads((RESULTS / "all_models_static_fits.json").read_text())
    fit_rows = []
    offset_rows = []
    for model in dynamic.MODELS:
        for parity in dynamic.PARITIES:
            fit = polynomials[f"{model}_{parity}"]
            for ratio in (.95, .98, .99):
                group = [row for row in static_rows if (row["model"], row["parity"], row["ell_over_ell_ext"])
                         == (model, parity, ratio)]
                values = [row["k2_static_direct"] for row in group]
                offset_rows.append(dict(model=model, parity=parity, ell_over_ell_ext=ratio,
                                        static_spread=max(values)-min(values)))
                if ratio == .95:
                    continue
                reference = group[0]
                predicted = sum(a * reference["ell_over_M"] ** power
                                for a, power in zip(fit["fit_coefficients"], fit["fit_powers"]))
                difference = abs(predicted - values[0])
                fit_rows.append(dict(model=model, parity=parity, ell_over_ell_ext=ratio,
                                     fit_k2=predicted, direct_k2=values[0], absolute_difference=difference,
                                     relative_difference_percent=100 * difference / abs(values[0])))
            values = [row["delta_k_real"] for row in dynamic_rows
                      if (row["model"], row["parity"]) == (model, parity)]
            spread = max(values)-min(values)
            offset_rows[-1].update(dynamic_reference=values[0], dynamic_spread=spread,
                                   relative_dynamic_spread_percent=100*spread/abs(values[0]))
    columns = tuple(offset_rows[-1])
    write_csv(TABLES / "Near_extremal_horizon_offsets.csv",
              [{key: row.get(key, "") for key in columns} for row in offset_rows])
    write_csv(TABLES / "Near_extremal_static_extrapolation.csv", fit_rows)
    return fit_rows, offset_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    radii = (10, 12, 14, 16)
    cases = [(24, radii, 1e-6, 2e-12, 2e-14), (26, radii, 2e-7, 2e-13, 2e-15),
             (24, (12, 14, 16, 18), 1e-6, 2e-12, 2e-14)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print("Bardeen polar: fitting the three small-charge scans", flush=True)
        samples = list(pool.map(small_charge_case, [(case, ratio) for case in cases for ratio in SMALL_RATIOS]))
        size = len(SMALL_RATIOS)
        scans = [samples[i:i + size] for i in range(0, len(samples), size)]
        outer_rows = [row for rows in pool.map(outer_boundary_case, SMALL_RATIOS[:8]) for row in rows]
        cases = [(model, parity, offset) for model in dynamic.MODELS for parity in dynamic.PARITIES
                 for offset in dynamic.OFFSETS]
        extremal = list(pool.map(extremal_case, cases))
    fits, derivatives, radial = small_charge_summary(scans, outer_rows)
    fit_rows, offset_rows = extremal_summary([row for rows, _ in extremal for row in rows],
                                            [row for _, row in extremal])
    a2_values = [row["a2"] for row in fits]
    summary = dict(small_charge_a2_range=[min(a2_values), max(a2_values)],
                   small_charge_a2_spread=max(a2_values) - min(a2_values),
                   zero_charge_derivatives=[row["a2"] for row in derivatives],
                   radial_a2=[row["a2"] for row in radial],
                   maximum_log_coefficient_error=max(abs(row["log_coefficient"]-row["expected_log_coefficient"])
                                                     for row in outer_rows),
                   maximum_static_fit_error=max(row["absolute_difference"] for row in fit_rows),
                   maximum_relative_static_fit_error_percent=max(row["relative_difference_percent"] for row in fit_rows),
                   maximum_static_horizon_spread=max(row["static_spread"] for row in offset_rows),
                   maximum_dynamic_horizon_spread=max(row["dynamic_spread"] for row in offset_rows if "dynamic_spread" in row),
                   maximum_relative_dynamic_horizon_spread_percent=max(
                       row["relative_dynamic_spread_percent"] for row in offset_rows if "dynamic_spread" in row))
    (RESULTS / "remaining_convergence_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
