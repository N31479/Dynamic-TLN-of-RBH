"""Check the Hayward polar sign reversal under changes of numerical controls."""

from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np
import mpmath as mp

import metric_prescription_check as check


def calculate(case):
    radial_order, frequency_order, radii = case
    charge = .9*check.master.extremal_charge("hayward", 1.)
    model = check.master.build_model("hayward", charge, 1.)
    modes = check.build_modes("hayward", charge, radial_order, frequency_order, 5)
    ts, tr, _, _ = check.s.physical_transform(model, modes)
    transform = np.zeros((4, 4), complex)
    transform[:2, :2] = ts
    transform[2:, 2:] = tr
    ops = check.operators(mp.sqrt(mp.mpf(12)/25))
    controls = dict(horizon_offset=2e-6, rtol=2e-12, atol=2e-14)

    def extrapolate(samples):
        return check.s.extrapolate(radii, samples, .001, frequency_order)[0]

    def evaluate(omega):
        samples = [check.s.response_coeff(model, modes, (ts, tr), omega, r, controls)
                   for r in radii]
        amplitudes = np.array([(1., 0., sample[0], sample[1]) for sample in samples])
        lead = check.branch_coeff(modes, ops, omega, -4) @ transform
        tail = check.branch_coeff(modes, ops, omega, 6) @ transform
        sources = amplitudes @ lead
        terms = amplitudes*tail/sources[:, None]
        return amplitudes[:, 2], terms

    cg0, terms0 = evaluate(0.)
    rows = []
    for omega in (.0005, .001, .002, .004):
        cg, terms = evaluate(omega)
        term_differences = [extrapolate(col).real for col in (terms-terms0).T]
        rows.append(dict(
            radial_order=radial_order, outer_frequency_power=2*frequency_order,
            radii=" ".join(f"{r:g}" for r in radii), omega_M=omega,
            delta_can_real=-extrapolate(cg-cg0).real,
            delta_full_real=-sum(term_differences),
            delta_local_tail_normalized_real=term_differences[0],
            delta_grav_tail_normalized_real=term_differences[2],
            delta_em_tail_normalized_real=term_differences[3],
        ))
    return rows


def main():
    cases = [(18, 2, (10., 12., 14., 16.)), (18, 2, (9., 11., 13., 15.)),
             (22, 3, (10., 12., 14., 16.))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for case in pool.map(calculate, cases) for row in case]
    with (check.ROOT.parent / "tables/Hayward_polar_metric_prescription_controls.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
