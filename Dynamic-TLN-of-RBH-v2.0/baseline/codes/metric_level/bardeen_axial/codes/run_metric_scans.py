from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
from bardeen_axial_metric_solver import solve_ratio
ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results'
RES.mkdir(exist_ok=True)
charge_ratios=[0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]
charge_freqs=[.002,.004,.006]
frequency_ratios=[.5,.8,.95]
frequency_grid=[.001,.002,.003,.004,.005,.006]
allrows=[];allwins=[]
needed={r:set(charge_freqs) for r in charge_ratios}
needed[0.].update(frequency_grid)
for r in frequency_ratios:needed.setdefault(r,set()).update(frequency_grid)
for ratio in sorted(needed):
    rows,wins=solve_ratio(ratio,sorted(needed[ratio]));allrows.extend(rows);allwins.extend(wins);print('done',ratio,flush=True)

schw={float(r['omega_M']):complex(float(r['raw_delta_real']),float(r['raw_delta_imag'])) for r in allrows if float(r['ell_over_ell_ext'])==0.}
for r in allrows:
    z=complex(float(r['raw_delta_real']),float(r['raw_delta_imag']))-schw[float(r['omega_M'])]
    r['schwarzschild_subtracted_delta_real']=z.real;r['schwarzschild_subtracted_delta_imag']=z.imag
    r['k_metric_real']=float(r['k_static'])+z.real;r['k_metric_imag']=z.imag
for fn,data in [('bardeen_axial_metric_dynamic_tln.csv',allrows),('bardeen_axial_metric_windows.csv',allwins)]:
    with (RES/fn).open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
summary={'definition':'metric h0 source-response ratio with unit gravitational source, zero independent electromagnetic source, independently recovered static baseline, and equal-frequency Schwarzschild finite-part subtraction','charge_ratios':charge_ratios,'charge_scan_frequencies':charge_freqs,'frequency_scan_ratios':frequency_ratios,'frequency_grid':frequency_grid,'max_window_residual':max(float(r['window_max_residual']) for r in allrows),'max_em_source_abs':max(float(r['em_source_abs']) for r in allwins),'max_grav_source_error':max(float(r['grav_source_error']) for r in allwins)}
(RES/'bardeen_axial_metric_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
