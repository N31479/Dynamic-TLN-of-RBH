"""Check generated outputs against the numerical results supplied with the paper."""
from pathlib import Path
import argparse
import csv
import json
from export_manuscript_tables import MANUSCRIPT_TABLES
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'codes/results/response_checks';EXPECTED=ROOT/'expected/response_checks'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()
    checks=[]
    def check(name,value,target,atol,rtol=0.):
        error=abs(value-target);limit=atol+rtol*abs(target)
        checks.append(dict(name=name,value=value,reference=target,absolute_difference=error,tolerance=limit,passed=error<=limit))
    for model in ['bardeen','hayward','fan_wang']:
        for parity in ['polar','axial']:
            name=f'{model}_{parity}.json';a=json.loads((DATA/name).read_text());b=json.loads((EXPECTED/name).read_text());ref={r['omega_M']:r for r in b['rows']}
            for r in a['rows']:
                om=r['omega_M']
                if om in [.002,.004,.006]:check(f'{model}_{parity}_delta_{om}',r['delta_real'],ref[om]['delta_real'],5e-8,5e-4)
                if parity=='polar' and om in [.0005,.001,.002,.004]:check(f'{model}_plateau_{om}',r['scaled_delta'],ref[om]['scaled_delta'],.03,5e-4)
    a=json.loads((DATA/'prescription_comparison.json').read_text());b=json.loads((EXPECTED/'prescription_comparison.json').read_text())
    for r,s in zip(a['rows'],b['rows']):
        for key in ['source_coefficient_real','local_tail_real','response_g_tail_real','total_response_real','canonical_k_real','full_metric_k_real']:
            check(f'prescription_{r["omega_M"]}_{key}',r[key],s[key],5e-7)
    a=json.loads((DATA/'schwarzschild_benchmark.json').read_text());b=json.loads((EXPECTED/'schwarzschild_benchmark.json').read_text())
    for r,s in zip(a['rows'],b['rows']):
        if r['omega_M']<=.002:
            check(f'Schwarzschild_conservative_{r["omega_M"]}',r['real_over_omega2'],s['real_over_omega2'],.03)
            check(f'Schwarzschild_dissipative_{r["omega_M"]}',r['imag_over_omega'],s['imag_over_omega'],.002)
        checks.append(dict(name=f'current_{r["omega_M"]}',value=r['flux_relative_error'],tolerance=1e-7,passed=r['flux_relative_error']<1e-7))
    check('Schwarzschild_source_logarithm',a['log_coefficient'],128/5,1e-8)
    for model in ['bardeen','hayward','fan_wang']:
        for parity in ['polar','axial']:
            for axis in ['ell_ratio','frequency']:
                for ext in ['pdf','png']:
                    p=ROOT/f'figures/{model}_{parity}_metric_dynamic_tln_vs_{axis}.{ext}'
                    checks.append(dict(name=p.name,passed=p.is_file() and p.stat().st_size>1000))
    for model in ['bardeen', 'hayward', 'fan_wang']:
        for parity in ['polar', 'axial']:
            for extension in ['pdf', 'png']:
                path = ROOT / 'figures' / f'{model}_{parity}_qnm_proximity.{extension}'
                checks.append(dict(name=path.name, passed=path.is_file() and path.stat().st_size > 1000))
    for filename in ['scalar_shell_eft_all_models.pdf', 'all_models_static_direct.pdf',
                     'tensor_probe_all_models.pdf']:
        path = ROOT / 'figures' / filename
        checks.append(dict(name=filename, passed=path.is_file() and path.stat().st_size > 1000))
    for name in (*MANUSCRIPT_TABLES, 'Table_10_axial_frequency_order_convergence',
                 'Schwarzschild_regularization_limit', 'Schwarzschild_analytic_coefficients'):
        for extension in ['csv', 'tex']:
            path = ROOT / 'tables' / f'{name}.{extension}'
            checks.append(dict(name=path.name, passed=path.is_file() and path.stat().st_size > 30))

    with (ROOT / 'tables/Axial_scaling_controls.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if (row['match_radii'] == '10 12 14 16' and float(row['omega_M']) == .004
                and int(row['maximum_omega_power']) == 6):
                name = f"{row['model']}_axial_quadratic_ratio_N{row['series_order']}"
                check(name, float(row['ratio_0p004_over_0p002']), 4., .08)
    for filename, reference in [
        ('Hayward_polar_metric_prescription_controls.csv', (8.97e-5, -8.11e-5)),
        ('Fan_Wang_axial_metric_prescriptions.csv', (5.88e-7, -5.80e-6)),
    ]:
        with (ROOT / 'tables' / filename).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        controls = [row for row in rows if float(row['omega_M']) == .002]
        checks.append(dict(name=filename + '_control_count', passed=len(controls) == 3))
        for row in controls:
            label = f"{filename}_{row['outer_frequency_power']}_{row['radii']}"
            for field, target in zip(('delta_can_real', 'delta_full_real'), reference):
                check(f'{label}_{field}', float(row[field]), target, 0., .03)
        for row in rows:
            if float(row['omega_M']) > 0.:
                checks.append(dict(name=filename + '_opposite_corrections',
                                   passed=float(row['delta_can_real']) > 0. > float(row['delta_full_real'])))
    if args.convergence:
        results = json.loads((ROOT / 'codes/results/remaining_convergence_summary.json').read_text())
        for index, value in enumerate(results['small_charge_a2_range']):
            check(f'Bardeen_small_charge_a2_bound_{index}', value, .08, 5e-4)
        for index, value in enumerate(results['zero_charge_derivatives']):
            check(f'Bardeen_zero_charge_derivative_{index}', value, .08, 5e-4)
        for index, (value, reference) in enumerate(zip(results['radial_a2'], (.02996, .06886, .08, .08), strict=True)):
            check(f'Bardeen_outer_boundary_a2_{index}', value, reference, 5e-4)
        check('Bardeen_polar_log_coefficient', results['maximum_log_coefficient_error'], 0., 1e-10)
        check('near_extremal_static_fit_absolute_error', results['maximum_static_fit_error'], 9.92e-4, 3e-6)
        check('near_extremal_static_fit_relative_error_percent', results['maximum_relative_static_fit_error_percent'], .046, .002)
        limits = {
            'maximum_static_horizon_spread': 6e-7,
            'maximum_dynamic_horizon_spread': 3.5e-7,
            'maximum_relative_dynamic_horizon_spread_percent': 10.0,
        }
        for name, limit in limits.items():
            value = results[name]
            checks.append(dict(name=name, value=value, upper_bound=limit, passed=0 <= value <= limit))
    report=dict(passed=all(r['passed'] for r in checks),checks=checks)
    (ROOT/'verification_report.json').write_text(json.dumps(report,indent=2)+'\n')
    failures=[r for r in checks if not r['passed']]
    print(f'{len(checks)-len(failures)}/{len(checks)} reproduction checks passed.')
    if failures:
        for r in failures:print(r)
        raise SystemExit('Results differ beyond the supplied numerical tolerances; see verification_report.json.')
if __name__=='__main__':main()
