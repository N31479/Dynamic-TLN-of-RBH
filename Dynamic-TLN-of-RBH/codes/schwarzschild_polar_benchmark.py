"""Finite-frequency Zerilli response in the Darboux-transformed RW basis (M=1)."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

CODE_DIR = Path(__file__).resolve().parent
METRIC_DIR = CODE_DIR / "metric_level"
sys.path[:0] = [
    str(METRIC_DIR / "bardeen_polar_charge/codes"),
    str(METRIC_DIR / "bardeen_axial/codes"),
]

from bardeen_axial_metric_solver import build_model
from bardeen_polar_nearzone_dynamic_tln import extrapolate_windows, horizon_basis
from bardeen_axial_nearzone_basis import build_modes, evaluate

RADII = np.array([10., 12., 14., 16.])
FREQUENCIES = (0.0005, 0.001, 0.002)
KAPPA = 2.0  # Quadrupole, M=1.
RTOL = 2e-13
ATOL = 2e-15


def zerilli_wave(omega, radii, horizon_offset):
    def potential_over_f(r):
        return (24*r**3 + 24*r**2 + 36*r + 18) / (r**3 * (2*r + 3)**2)

    def equation(r, state):
        y, dy = state
        f = (r - 2) / r
        return dy, (potential_over_f(r)*y - (2/r**2 - 2j*omega)*dy) / f

    # Z=e^{-i omega r_*} y with y=1 at the horizon.
    r0 = 2 + horizon_offset
    first = potential_over_f(2) / (0.5 - 2j*omega)
    y0 = 1 + horizon_offset*first
    solution = solve_ivp(
        equation, (r0, radii[-1]), [y0, first], t_eval=radii,
        method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.25,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    y, dy = solution.y
    dz = (1 - 2/radii)*dy - 1j*omega*y
    current = np.imag(np.conj(y)*dz)
    initial_current = np.imag(np.conj(y0)*((r0 - 2)/r0*first - 1j*omega*y0))
    return np.column_stack((y, dz)), current, initial_current


def mapped_branches(modes, omega, radii):
    f = 1 - 2/radii
    denominator = radii*(2*radii + 3)
    w = KAPPA + 3*f/denominator
    dw = 3*f*(2/radii**2/denominator - f*(4*radii + 3)/denominator**2)
    v_rw = f*(6/radii**2 - 6/radii**3)
    columns = []
    for exponent, coefficients in modes:
        value, derivative = evaluate(coefficients, exponent, omega, radii)
        leading = coefficients[0, 0, 0, 0]
        psi = value[:, 0]/leading
        dpsi = f*derivative[:, 0]/leading
        z = (dpsi + w*psi)/KAPPA
        dz = ((v_rw - omega**2 + dw)*psi + w*dpsi)/KAPPA
        columns.append(np.column_stack((z, dz)))
    return np.stack(columns, axis=-1)


def run(radii=RADII, radial_order=22, omega_order=2, horizon_offset=2e-6):
    modes = build_modes(0., radial_order, omega_order, 6)[::2]

    model = build_model(0.)

    def extract(omega):
        wave, current, initial_current = zerilli_wave(omega, radii, horizon_offset)
        release_wave = np.empty_like(wave)
        for index, radius in enumerate(radii):
            value, derivative = horizon_basis(
                model, omega, radius, horizon_offset=horizon_offset, rtol=RTOL, atol=ATOL,
            )
            release_wave[index] = value[0, 0], model.f(radius)*derivative[0, 0]
        matrix = mapped_branches(modes, omega, radii)
        amplitudes = np.linalg.solve(matrix, np.stack((wave, release_wave), axis=-1))
        return amplitudes[:, 1, :]/amplitudes[:, 0, :], current, initial_current

    static, _, _ = extract(0.)
    rows = []
    for omega in FREQUENCIES:
        ratios, current, initial_current = extract(omega)
        delta, release_delta = (
            extrapolate_windows(radii, correction, omega, omega_order)[0]
            for correction in (ratios - static).T
        )
        rows.append({
            "M_omega": omega,
            "real_delta_over_omega2": delta.real/omega**2,
            "imag_over_omega": delta.imag/omega,
            "relative_current_error": float(np.max(np.abs(current/initial_current - 1))),
            "release_real_delta_over_omega2": release_delta.real/omega**2,
            "release_imag_over_omega": release_delta.imag/omega,
        })
    exponent, coefficients = modes[0]
    leading = coefficients[0, 0, 0, 0].real
    log_growing = -0.5*coefficients[1, int(-exponent - 2), 1, 0].real/leading
    log_response = -0.5*coefficients[1, int(8 - exponent), 1, 0].real/leading
    # W/kappa mixes the growing logarithm into the response power at order r^-5.
    mapped_log_response = log_response - (189/32)*log_growing
    return {
        "mapped_source_log_coefficient": mapped_log_response,
        "max_abs_static_response": float(np.max(np.abs(static))),
        "rows": rows,
    }


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    output = CODE_DIR / "results/response_checks/schwarzschild_polar_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result + "\n")
    print(result)
