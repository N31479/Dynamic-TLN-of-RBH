"""Plot the uncalibrated canonical response with its common static anchor."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

from metric_plot_layout import add_metric_legend, metric_figure
ROOT=Path(__file__).resolve().parent
FIG=ROOT.parent/'figures'

def read(path):
 rows=list(csv.DictReader(path.open()))
 for r in rows:
  for k,v in r.items():
   if k!='model':
    try:r[k]=float(v)
    except ValueError:pass
 return rows

def draw(rows,model,parity):
 xkey='Momega' if 'Momega' in rows[0] else 'omega_M'
 ykey='k_dynamic_real' if parity=='polar' else 'k_metric_real'
 dkey='delta_real' if 'delta_real' in rows[0] else 'delta_k_real'
 fig, ax, correction, legend_axis = metric_figure()
 static={r['ell_over_ell_ext']:r['k_static'] for r in rows};xs=sorted(static)
 ax.plot(xs,[static[x] for x in xs],'--',label=r'Static ($M\omega=0$)')
 for om,mark in zip([.002,.004,.006],['o','s','^']):
  rr=sorted([r for r in rows if abs(r[xkey]-om)<1e-12],key=lambda r:r['ell_over_ell_ext'])
  if not rr:continue
  x=[r['ell_over_ell_ext'] for r in rr];line,=ax.plot(x,[r[ykey] for r in rr],marker=mark,ms=3,lw=1.2,label=rf'$M\omega={om:.3f}$')
  correction.plot(x,[1e4*r[dkey] for r in rr],color=line.get_color(),marker=mark,ms=2,lw=.9)
 ax.set(xlabel=r'$\ell/\ell_{\rm ext}$',ylabel=rf'$k_{{20}}^{{\rm {parity}}}(\omega)$');ax.grid(alpha=.22)
 add_metric_legend(ax, legend_axis)
 correction.set(xlabel=r'$\ell/\ell_{\rm ext}$',ylabel=r'$10^4\Delta k_2$');correction.xaxis.label.set_size(8);correction.yaxis.label.set_size(8);correction.grid(alpha=.2)
 fig.savefig(FIG/f'{model}_{parity}_metric_dynamic_tln_vs_ell_ratio.pdf');fig.savefig(FIG/f'{model}_{parity}_metric_dynamic_tln_vs_ell_ratio.png',dpi=220);plt.close(fig)
 fig, ax, correction, legend_axis = metric_figure()
 available=sorted(set(r['ell_over_ell_ext'] for r in rows));ratios=[min(available,key=lambda a:abs(a-x)) for x in [.5,.8,.95]]
 for ratio in ratios:
  rr=sorted([r for r in rows if abs(r['ell_over_ell_ext']-ratio)<1e-12 and 0<r[xkey]<=.006000001],key=lambda r:r[xkey]);w=[0.]+[r[xkey] for r in rr]
  # Some supplied charge scans contain one row per frequency; remove repeated entries.
  rr=list({r[xkey]:r for r in rr}.values());w=[0.]+[r[xkey] for r in rr]
  line,=ax.plot(w,[rr[0]['k_static']]+[r[ykey] for r in rr],'o-',ms=3,lw=1.2,label=rf'$\ell/\ell_{{\rm ext}}={ratio:.2f}$')
  correction.plot(w,[0.]+[1e4*r[dkey] for r in rr],color=line.get_color(),marker='o',ms=2,lw=.9)
 ax.set(xlabel=r'$M\omega$',ylabel=rf'$k_{{20}}^{{\rm {parity}}}(\omega)$');ax.grid(alpha=.22)
 add_metric_legend(ax, legend_axis)
 correction.set(xlabel=r'$M\omega$',ylabel=r'$10^4\Delta k_2$');correction.xaxis.label.set_size(8);correction.yaxis.label.set_size(8);correction.grid(alpha=.2)
 fig.savefig(FIG/f'{model}_{parity}_metric_dynamic_tln_vs_frequency.pdf');fig.savefig(FIG/f'{model}_{parity}_metric_dynamic_tln_vs_frequency.png',dpi=220);plt.close(fig)

def main():
 FIG.mkdir(exist_ok=True)
 rows=read(ROOT/'metric_level/bardeen_polar_charge/results/bardeen_polar_metric_dynamic_tln_charge_scan_long.csv');draw(rows,'bardeen','polar')
 rows=read(ROOT/'metric_level/bardeen_axial/results/bardeen_axial_metric_dynamic_tln.csv');draw(rows,'bardeen','axial')
 rows=read(ROOT/'metric_level/hayward_fanwang_axial/results/hayward_fanwang_axial_metric_dynamic_tln.csv')
 for model in ['hayward','fan_wang']:draw([r for r in rows if r['model']==model],model,'axial')
if __name__=='__main__':main()
