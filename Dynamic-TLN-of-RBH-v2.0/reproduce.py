"""Reproduce the regular black hole tidal response calculations."""
from pathlib import Path
import argparse, os, platform, shutil, subprocess, sys, json

ROOT = Path(__file__).resolve().parent
COUPLED = ROOT / 'coupled'
BASE = ROOT / 'baseline'

def run(directory, script, *args):
    print(f'Running {directory.name}/{script}', flush=True)
    subprocess.run([sys.executable, str(directory/script), *args], cwd=directory, check=True)

def core(*scripts):
    for script in scripts: run(COUPLED, script+'.py')

def baseline(*args):
    run(BASE, *args)

def compile_cpp():
    mac=platform.system()=='Darwin'
    flags=['-dynamiclib'] if mac else ['-shared','-fPIC']
    subprocess.run([os.environ.get('CXX','clang++' if mac else 'g++'),
                    '-std=c++17','-O3',*flags,'evolve.cpp','-o','evolve.so'],cwd=COUPLED,check=True)

def modes():
    compile_cpp()
    core('poles','ring','realaxis','rivals','check_scatter','combine')

def limits():
    core('vacuum','low','rapid','response')
    shutil.copy2(COUPLED/'data/response.csv',COUPLED/'data/baseline_response.csv')
    core('limits','radial','riccati','reconstruction')

def probes():
    baseline('codes/derive_all_static_tln.py')
    baseline('codes/tensor_probe_response.py','--output-root',str(BASE))
    baseline('codes/scalar_shell_eft_all_models.py')
    shutil.copy2(BASE/'codes/results/all_models_static_direct.csv',COUPLED/'data/all_models_static_direct.csv')
    core('fit_static')
    for n in ('tensor_probe_all_models','scalar_shell_eft_all_models'):
        for ext in ('.pdf','.png'):
            f=BASE/'figures'/f'{n}{ext}'
            shutil.copy2(f,ROOT/'figures'/f.name)

def baseline_controls(workers):
    baseline('codes/recompute_metric_scans.py','--workers',str(workers))
    for n,args in [
      ('response_diagnostics',[]),('response_diagnostics',['--shifted-window']),
      ('metric_prescription_check',[]),('polar_full_metric_controls',[]),
      ('axial_full_metric_check',['--workers',str(workers)]),
      ('schwarzschild_response_benchmark',[]),('reproduce_convergence',['--workers',str(workers)]),
      ('process_polar_scans',[]),('plot_canonical_responses',[]),('plot_qnm_proximity',[]),
      ('dynamic_tln_convergence',[]),('export_manuscript_tables',[]),
      ('axial_scaling_check',['--workers',str(workers)]),('verify_reproduction',['--convergence'])]:
        baseline('codes/'+n+'.py',*args)

def figures():
    core('merge_response','export','table','charts','plot_static')
    for name in ('Scaled_response','Fan_Wang_axial_peaks','Dissipative_response','all_models_static_direct'):
        for ext in ('.pdf','.png'):
            f=COUPLED/'figures'/f'{name}{ext}'
            if f.exists():shutil.copy2(f,ROOT/'figures'/f.name)
    run(ROOT,'export_release_tables.py')

def verify():
    core('verify','verify_reference')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',default='verify',choices=[
        'verify','figures','axial','polar','conservative','limits','modes','precision',
        'probes','baseline-controls','coupled','full','all'])
    parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args()
    if a.workers<1:parser.error('workers must be positive')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[k]='1'
    os.environ['MPLBACKEND']='Agg'
    for p in (ROOT/'figures',ROOT/'tables',COUPLED/'data',COUPLED/'figures'):
        p.mkdir(exist_ok=True)
    if a.mode=='verify':
        verify();return
    if a.mode=='baseline-controls':
        baseline_controls(a.workers);return
    if a.mode=='precision':
        for p in ('polar','axial'): run(COUPLED,'precision_check.py','--parity',p)
        return
    if a.mode in ('limits','coupled','full','all'): limits()
    if a.mode in ('polar','conservative','coupled','full','all'): core('polar')
    if a.mode in ('axial','conservative','coupled','full','all'): core('axial')
    if a.mode in ('modes','coupled','full','all'): modes()
    if a.mode in ('probes','full','all'): probes()
    if a.mode=='all':baseline_controls(a.workers)
    figures()
    verify()

if __name__=='__main__':main()
