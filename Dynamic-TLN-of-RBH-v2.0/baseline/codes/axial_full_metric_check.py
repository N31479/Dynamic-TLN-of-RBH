"""Compare the canonical and reconstructed metric corrections for Fan--Wang."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
TABLES = ROOT.parent / "tables"
sys.path.insert(0, str(ROOT / "metric_level/hayward_fanwang_axial/codes"))

import rbh_axial_metric_solver as solver
from rbh_axial_asymptotic import asymptotic_series
from rbh_axial_nearzone_basis import build_modes

RATIO = .9
MODEL = "fan_wang"
FREQUENCIES = (0., .0005, .001, .002, .004)
CONTROLS = dict(horizon_offset=2e-6, rtol=2.3e-14, atol=2.3e-16)
RADII = (10., 12., 14., 16.)


def metric_coefficients(modes, omega, f_series, power):
    """Extract a metric power in the log(r/2M) convention, with M=1."""
    log_t = -np.log(2.) / 2
    result = []
    for exponent, coefficients in modes:
        value = 0j
        for k, frequency_terms in enumerate(coefficients):
            for n, logarithmic_terms in enumerate(frequency_terms):
                e = exponent - 4*k + n
                f_index = int(round(power - e))
                if not (0 <= f_index < len(f_series) and abs(e + f_index - power) < 1e-7):
                    continue
                for j, c in enumerate(logarithmic_terms[:, 0]):
                    # h0 = f(1 + r*d/dr)Psi/2, with r*d/dr = -t*d/dt / 2.
                    metric = (1 - e/2)*log_t**j
                    if j:
                        metric -= j*log_t**(j-1)/2
                    value += omega**(2*k)*f_series[f_index]*c*metric/2
        result.append(value)
    return np.array(result)


def calculate(case):
    order, radii = case
    charge = RATIO*solver.master.extremal_charge(MODEL, 1.)
    model = solver.build_model(MODEL, charge)
    modes = build_modes(MODEL, charge, 26, order, 6, 1.)
    ts, tr, _, _ = solver.physical_transform(model, modes)
    transform = (ts, tr)
    f_series, _, _ = asymptotic_series(MODEL, charge, 36)

    def extract(values):
        return solver.extrapolate(radii, values, .001, order)[0]

    def metric_at(omega):
        amplitudes = np.array([solver.response_coeff(model, modes, transform, omega, r, CONTROLS)
                               for r in radii])
        lead = metric_coefficients(modes, omega, f_series, -6)
        tail = metric_coefficients(modes, omega, f_series, 4)
        return amplitudes[:, :2], lead[:2] @ ts, lead[2:] @ tr, tail[:2] @ ts, tail[2:] @ tr

    def reconstruct(amplitudes, lead_source, lead_response, tail_source, tail_response):
        sources = lead_source[0] + amplitudes @ lead_response
        responses = tail_source[0] + amplitudes @ tail_response
        return sources, responses

    static = metric_at(0.)
    static_source, static_tail = reconstruct(*static)
    anchor = solver.direct_static_fit(model)
    for omega in FREQUENCIES:
        amps, lead_src, lead_resp, tail_src, tail_resp = static if omega == 0 else metric_at(omega)
        sources, responses = reconstruct(amps, lead_src, lead_resp, tail_src, tail_resp)
        dcg = extract(amps[:, 0] - static[0][:, 0])
        dq = extract(responses/sources - static_tail/static_source)
        cg, ce = (extract(amps[:, col]) for col in (0, 1))
        yield dict(omega_M=omega, outer_frequency_power=2*order,
                   radii=" ".join(f"{r:g}" for r in radii),
                   source_real=extract(sources).real,
                   local_tail_real=tail_src[0].real,
                   gravitational_tail_real=(cg*tail_resp[0]).real,
                   electromagnetic_tail_real=(ce*tail_resp[1]).real,
                   total_tail_real=extract(responses).real,
                   static_anchor=anchor, delta_can_real=dcg.real, delta_full_real=dq.real,
                   canonical_k_real=anchor+dcg.real, full_metric_k_real=anchor+dq.real)


def run_case(case):
    return list(calculate(case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = [(3, RADII), (3, (9., 11., 13., 15.)), (4, RADII)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for result in pool.map(run_case, cases) for row in result]
    TABLES.mkdir(exist_ok=True)
    with (TABLES / "Fan_Wang_axial_metric_prescriptions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
