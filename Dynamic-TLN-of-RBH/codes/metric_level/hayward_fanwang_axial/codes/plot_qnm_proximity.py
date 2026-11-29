from __future__ import annotations
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results';FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
rows=list(csv.DictReader((RES/'hayward_fanwang_axial_broad_response.csv').open()))
for r in rows:
    for k,v in list(r.items()):
        try:r[k]=float(v)
        except:pass
ring=list(csv.DictReader((RES/'hayward_fanwang_axial_ringdown.csv').open()))
for r in ring:
    for k,v in list(r.items()):
        try:r[k]=float(v)
        except:pass
labels={'hayward':'Hayward','fan_wang':'Fan--Wang'}
for model in ('hayward','fan_wang'):
    fig,ax=plt.subplots(figsize=(7.2,5.0))
    for ratio in (.6,.9,.97):
        rr=sorted([x for x in rows if x['model']==model and abs(x['ell_over_ell_ext']-ratio)<1e-12 and int(x['strict_controls'])==0],key=lambda x:x['omega_M'])
        ymax=max(x['delta_Rgg_abs'] for x in rr)
        ax.plot([x['omega_M'] for x in rr],[x['delta_Rgg_abs']/ymax for x in rr],lw=1.4,label=rf'$\ell/\ell_{{\rm ext}}={ratio:.2f}$')
        rd=next(x for x in ring if x['model']==model and abs(x['ell_over_ell_ext']-ratio)<1e-12)
        ax.axvline(rd['ringdown_frequency_M'],ls=':',lw=1.0,alpha=.75)
        ax.plot(rd['real_axis_peak_M'],1.0,marker='o',ms=4)
    ax.set(xlabel=r'$M\omega$',ylabel=r'$|\mathcal{R}_{gg}^{(-)}|/|\mathcal{R}_{gg}^{(-)}|_{\rm max}$',title=f"{labels[model]} axial QNM proximity")
    ax.grid(alpha=.22);ax.legend(frameon=False,loc='best')
    ax.text(.02,.03,'Circles: real-axis maxima\nDotted lines: ringdown frequencies',transform=ax.transAxes,fontsize=8,va='bottom')
    fig.tight_layout();stem=f'{model}_axial_qnm_proximity';fig.savefig(FIG/f'{stem}.png',dpi=300);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig)
