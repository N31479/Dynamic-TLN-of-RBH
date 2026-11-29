"""Reproduce low-frequency and prescription checks for the manuscript."""
from pathlib import Path
import sys,json,csv,argparse,subprocess
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'response_checks'
FREQ=[.00025,.0005,.001,.002,.004,.006]
TABLE_FREQUENCIES = [.002, .004, .006]
STANDARD_RADII = [10., 12., 14., 16.]
SHIFTED_RADII = [9., 11., 13., 15.]

def worker(model, parity, shifted_window):
    folder=('bardeen_polar_charge' if parity=='polar' and model=='bardeen' else 'hayward_fanwang_polar' if parity=='polar' else 'bardeen_axial' if model=='bardeen' else 'hayward_fanwang_axial')
    sys.path.insert(0,str(ROOT/'metric_level'/folder/'codes'))
    radii = SHIFTED_RADII if shifted_window else STANDARD_RADII
    frequencies = TABLE_FREQUENCIES if shifted_window else FREQ
    output = OUT / 'shifted_window' if shifted_window else OUT
    controls = dict(horizon_offset=2e-6, rtol=2e-12, atol=2e-14)
    if parity=='polar' and model=='bardeen':
        import bardeen_polar_nearzone_dynamic_tln as s
        from types import SimpleNamespace
        a=SimpleNamespace(mass=1.,charge_ratio=.9,series_order=18,omega_order=2,log_order=5,match_radii=radii,frequencies=frequencies,output_dir=output/'bardeen_polar',**controls)
        rows=s.run(a); wins=list(csv.DictReader((a.output_dir/'results'/'bardeen_polar_window_data.csv').open()))
        for row in rows:row['delta_real']=row['delta_k_real'];row['delta_imag']=row['delta_k_imag']
    elif parity=='polar':
        import rbh_polar_metric_solver as s
        rows,wins=s.solve(model,.9,frequencies,radii,**controls)
        for row in rows:row['delta_real']=row['raw_delta_real'];row['delta_imag']=row['raw_delta_imag']
    else:
        if model=='bardeen':
            import bardeen_axial_metric_solver as s
            rows,wins=s.solve_ratio(.9,frequencies,radii,controls=controls)
        else:
            import rbh_axial_metric_solver as s
            rows,wins=s.solve(model,.9,frequencies,radii,controls=controls)
        for row in rows:row['delta_real']=row['raw_delta_real'];row['delta_imag']=row['raw_delta_imag']
    for row in rows:row['scaled_delta']=row['delta_real']/row['omega_M']**2
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{model}_{parity}.json').write_text(
        json.dumps(dict(match_radii=radii, rows=rows, windows=wins), indent=2)
    )
    print(model,parity,[(r['omega_M'],r['scaled_delta']) for r in rows],flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['bardeen', 'hayward', 'fan_wang'])
    parser.add_argument('--parity', choices=['polar', 'axial'])
    parser.add_argument('--shifted-window', action='store_true',
                        help='recompute the Table 8 frequencies at the shifted matching radii')
    args = parser.parse_args()
    if bool(args.model) != bool(args.parity):
        parser.error('--model and --parity must be supplied together')
    if args.model:
        worker(args.model, args.parity, args.shifted_window)
    else:
        from concurrent.futures import ThreadPoolExecutor

        def run(pair):
            model, parity = pair
            command = [sys.executable, __file__, '--model', model, '--parity', parity]
            if args.shifted_window:
                command.append('--shifted-window')
            subprocess.run(command, check=True)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, [(model, parity) for parity in ['polar', 'axial']
                                for model in ['bardeen', 'hayward', 'fan_wang']]))
