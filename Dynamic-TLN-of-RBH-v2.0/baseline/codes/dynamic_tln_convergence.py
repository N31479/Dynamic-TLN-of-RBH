"""Export the canonical-response convergence and matching-window diagnostics."""
import csv
import json
from pathlib import Path

from response_diagnostics import OUT, SHIFTED_RADII, STANDARD_RADII, TABLE_FREQUENCIES

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    residuals = []
    shifts = []
    for parity in ('polar', 'axial'):
        for model in ('bardeen', 'hayward', 'fan_wang'):
            name = f'{model}_{parity}.json'
            standard = json.loads((OUT / name).read_text())
            shifted = json.loads((OUT / 'shifted_window' / name).read_text())
            if shifted['match_radii'] != SHIFTED_RADII:
                raise ValueError(f'Unexpected shifted matching radii for {name}')
            shifted_by_frequency = {row['omega_M']: row for row in shifted['rows']}
            for row in standard['rows']:
                frequency = row['omega_M']
                delta = row['delta_real']
                residual = row['window_max_residual']
                case = dict(model=model, parity=parity, ell_over_ell_ext=0.9, omega_M=frequency)
                residuals.append(dict(
                    **case, delta_k_real=delta, delta_k_over_Momega2=row['scaled_delta'],
                    window_max_residual=residual, fractional_window_residual=residual / abs(delta),
                ))
                if frequency in TABLE_FREQUENCIES:
                    shifted_delta = shifted_by_frequency[frequency]['delta_real']
                    difference = abs(shifted_delta - delta)
                    shifts.append(dict(
                        **case, standard_r_over_M=' '.join(map(str, STANDARD_RADII)),
                        shifted_r_over_M=' '.join(map(str, SHIFTED_RADII)),
                        standard_delta_k_real=delta, shifted_delta_k_real=shifted_delta,
                        absolute_change=difference, relative_change_percent=100 * difference / abs(delta),
                    ))
    write_csv(ROOT / 'codes/results/dynamic_tln_convergence.csv', residuals)
    write_csv(ROOT / 'tables/matching_window_sensitivity.csv', shifts)


if __name__ == '__main__':
    main()
