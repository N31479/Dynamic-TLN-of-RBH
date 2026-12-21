"""Extrapolate polar scan differences at paired matching radii."""
from pathlib import Path
import sys,csv,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
HERE=ROOT/'metric_level/hayward_fanwang_polar'
sys.path.insert(0,str(HERE/'codes'))
from rbh_polar_metric_solver import extrapolate
from run_metric_scans import plot

def read(path):return list(csv.DictReader(path.open()))
def write(path,rows):
 with path.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
 windows=read(HERE/'results/metric_window_diagnostics.csv');groups={}
 for r in windows:
  key=(r['model'],round(float(r['ell_over_ell_ext']),8),round(float(r['omega_M']),8));groups.setdefault(key,{})[float(r['match_radius'])]=r
 outputs=[]
 for name in ['hayward_fanwang_metric_charge_scan.csv','hayward_fanwang_metric_frequency_scan.csv']:
  rows=read(HERE/'results'/name)
  for r in rows:
   om=float(r['omega_M']);ratio=float(r['ell_over_ell_ext'])
   if om==0:continue
   key=(r['model'],round(1e-5 if ratio==0 else ratio,8),round(om,8));sub=groups[key];radii=sorted(sub)
   values=np.array([complex(float(sub[x]['delta_real']),float(sub[x]['delta_imag'])) for x in radii]);delta,rms,pred=extrapolate(radii,values,om,2);delta=-delta
   r['delta_real']=delta.real;r['delta_imag']=delta.imag;r['k_dynamic_real']=float(r['k_static'])+delta.real;r['k_dynamic_imag']=delta.imag;r['window_fit_rms']=rms;r['window_max_residual']=float(max(abs(values-pred)))
  write(HERE/'results'/name,rows);outputs.append([{k:float(v) if k!='model' else v for k,v in r.items()} for r in rows])
 plot(*outputs)
 figs=ROOT.parent/'figures'
 for f in (HERE/'figures').glob('*metric_dynamic_tln*'):
  if f.suffix in ['.pdf','.png']:shutil.copy2(f,figs/f.name)
if __name__=='__main__':run()
