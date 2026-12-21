"""Recompute the low-frequency scan grid used in the updated manuscript plots."""
from pathlib import Path
import argparse,csv,json,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/recomputed_scans'
MODELS=['bardeen','hayward','fan_wang']

def files(model,parity):
    if parity=='polar' and model=='bardeen':return [ROOT/'metric_level/bardeen_polar_charge/results/bardeen_polar_metric_dynamic_tln_charge_scan_long.csv']
    if parity=='polar':return [ROOT/'metric_level/hayward_fanwang_polar/results'/n for n in ['hayward_fanwang_metric_charge_scan.csv','hayward_fanwang_metric_frequency_scan.csv']]
    folder='bardeen_axial' if model=='bardeen' else 'hayward_fanwang_axial'
    name='bardeen_axial_metric_dynamic_tln.csv' if model=='bardeen' else 'hayward_fanwang_axial_metric_dynamic_tln.csv'
    return [ROOT/'metric_level'/folder/'results'/name]

def read(path):return list(csv.DictReader(path.open()))
def key(r):return (round(float(r['ell_over_ell_ext']),8),round(float(r.get('omega_M',r.get('Momega'))),8))
def write(path,rows):
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def worker(model,parity,ratios=None):
    folder='bardeen_polar_charge' if parity=='polar' and model=='bardeen' else 'hayward_fanwang_polar' if parity=='polar' else 'bardeen_axial' if model=='bardeen' else 'hayward_fanwang_axial'
    sys.path.insert(0,str(ROOT/'metric_level'/folder/'codes'))
    data=[r for f in files(model,parity) for r in read(f) if r.get('model',model)==model]
    grid={}
    for r in data:
        ratio,om=key(r)
        if om<=0 or (ratios and all(abs(ratio-x)>1e-8 for x in ratios)):continue
        grid.setdefault(ratio,set()).add(om)
    if parity=='polar' and model=='bardeen':import bardeen_polar_nearzone_dynamic_tln as s
    elif parity=='polar':import rbh_polar_metric_solver as s
    elif model=='bardeen':import bardeen_axial_metric_solver as s
    else:import rbh_axial_metric_solver as s
    OUT.mkdir(parents=True,exist_ok=True);output=[];windows=[]
    for ratio,freq in sorted(grid.items()):
        freq=sorted(freq);qratio=max(ratio,1e-5) if parity=='polar' else ratio
        if parity=='polar' and model=='bardeen':
            from types import SimpleNamespace
            target=OUT/f'bardeen_polar_{ratio:g}'
            a=SimpleNamespace(mass=1.,charge_ratio=qratio,series_order=18,omega_order=2,log_order=5,match_radii=[10.,12.,14.,16.],frequencies=freq,output_dir=target,horizon_offset=2e-6,rtol=2e-11,atol=2e-13)
            rows=s.run(a);win=read(target/'results/bardeen_polar_window_data.csv')
            for r in rows:
                delta=r['delta_k_real'];imag=r['delta_k_imag'];kst=0. if ratio==0 else r['k_static_reference']
                r.update(ell_over_ell_ext=ratio,delta_k_real=delta,delta_k_imag=imag,k_static=kst,k_dynamic_real=kst+delta,k_dynamic_imag=imag,Momega=r['omega_M'])
        elif parity=='polar':
            rows,win=s.solve(model,qratio,freq,[10.,12.,14.,16.])
            for r in rows:
                kst=0. if ratio==0 else r['k_static']
                r.update(ell_over_ell_ext=ratio,k_static=kst,delta_real=r['raw_delta_real'],delta_imag=r['raw_delta_imag'],k_dynamic_real=kst+r['raw_delta_real'],k_dynamic_imag=r['raw_delta_imag'])
        else:
            rows,win=s.solve_ratio(ratio,freq) if model=='bardeen' else s.solve(model,ratio,freq)
            for r in rows:r.update(delta_k_real=r['raw_delta_real'],delta_k_imag=r['raw_delta_imag'],k_metric_real=r['k_unsubtracted_real'],k_metric_imag=r['k_unsubtracted_imag'])
        output.extend(rows);windows.extend(win)
        print(f'{model} {parity}: completed ratio {ratio:g}, {len(freq)} frequencies',flush=True)
    (OUT/f'{model}_{parity}.json').write_text(json.dumps(dict(rows=output,windows=windows),indent=2)+'\n')

def merge():
    for parity in ['polar','axial']:
        seen=set()
        for model in MODELS:
            result=json.loads((OUT/f'{model}_{parity}.json').read_text())
            updates={key(r):r for r in result['rows']}
            for path in files(model,parity):
                rows=read(path)
                for r in rows:
                    if r.get('model',model)!=model or key(r) not in updates:continue
                    u=updates[key(r)]
                    for k in r:
                        if k in u:r[k]=u[k]
                write(path,rows)
        if parity=='polar':
            windows=[]
            for model in ['hayward','fan_wang']:windows+=json.loads((OUT/f'{model}_polar.json').read_text())['windows']
            path=ROOT/'metric_level/hayward_fanwang_polar/results/metric_window_diagnostics.csv'
            def wkey(r):return (r['model'],round(float(r['ell_over_ell_ext']),8),round(float(r['omega_M']),8),float(r['match_radius']))
            merged={wkey(r):r for r in read(path)}
            merged.update({wkey(r):r for r in windows})
            write(path,list(merged.values()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',nargs=2,metavar=('MODEL','PARITY'));p.add_argument('--ratios',nargs='+',type=float);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.worker:worker(*a.worker,ratios=a.ratios);return
    tasks=[(m,p) for p in ['polar','axial'] for m in MODELS]
    def run(t):
        args=[sys.executable,__file__,'--worker',*t]
        if a.ratios:args+=['--ratios',*[str(x) for x in a.ratios]]
        subprocess.run(args,check=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,tasks))
    merge()
if __name__=='__main__':main()
