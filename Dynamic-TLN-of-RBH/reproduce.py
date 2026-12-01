"""Reproduce the manuscript's metric-response plots, QNM-proximity plots, and tables."""
from pathlib import Path
import argparse,os,subprocess,sys,json,time,platform,importlib.metadata
ROOT=Path(__file__).resolve().parent

def run(script,*args):
    print(f'Running {script}',flush=True)
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True,env=os.environ.copy())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['data','tables','full','qnm'],default='full',help='data: export saved data; tables: recompute the table and convergence checks; full: also recompute the low-frequency plot grids (default); qnm: only the six QNM proximity plots from saved data')
    p.add_argument('--workers',type=int,default=2,help='maximum concurrent scan and convergence workers')
    a=p.parse_args()
    if a.workers<1:p.error('--workers must be positive')
    os.environ.setdefault('MPLBACKEND','Agg')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
    if a.mode == 'qnm':
        run('codes/plot_qnm_proximity.py')
        return
    (ROOT/'tables').mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'run_info.json').unlink(missing_ok=True)
    (ROOT/'verification_report.json').unlink(missing_ok=True)
    start=time.time()
    if a.mode=='full':run('codes/recompute_metric_scans.py','--workers',str(a.workers))
    if a.mode in ['tables','full']:
        run('codes/response_diagnostics.py')
        run('codes/response_diagnostics.py','--shifted-window')
        run('codes/metric_prescription_check.py')
        run('codes/polar_full_metric_controls.py')
        run('codes/axial_full_metric_check.py', '--workers', str(a.workers))
        run('codes/schwarzschild_response_benchmark.py')
        run('codes/reproduce_convergence.py', '--workers', str(a.workers))
    run('codes/process_polar_scans.py')
    run('codes/plot_canonical_responses.py')
    run('codes/plot_qnm_proximity.py')
    run('codes/dynamic_tln_convergence.py')
    run('codes/export_manuscript_tables.py')
    if a.mode == 'data':
        run('codes/axial_scaling_check.py', '--export-only')
    else:
        run('codes/axial_scaling_check.py', '--workers', str(a.workers))
    run('codes/verify_reproduction.py', *(['--convergence'] if a.mode != 'data' else []))
    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','matplotlib','mpmath','sympy']}
    report=dict(mode=a.mode,python=platform.python_version(),platform=platform.platform(),packages=versions,elapsed_seconds=round(time.time()-start,2))
    (ROOT/'run_info.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Finished in {report['elapsed_seconds']} s. Plots: figures/; tables: tables/.",flush=True)
if __name__=='__main__':main()
