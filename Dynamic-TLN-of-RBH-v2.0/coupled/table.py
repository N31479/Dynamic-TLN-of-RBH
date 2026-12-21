"""Export the two-branch comparison and paired detuning envelopes."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
def export_modes():
    q=pd.read_csv(ROOT/'data/detuning.csv')
    g=pd.read_csv(ROOT/'data/assigned_fits.csv').query("channel=='joint' and u>=.6")
    peak=pd.read_csv(ROOT/'data/peaks.csv').query("R in [900,1800]")
    names={'bardeen':'Bardeen','hayward':'Hayward','fan_wang':'Fan--Wang'}
    rows=[]
    tex=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Two quasinormal modes and the refined scattering maximum at $r_{\rm out}=1800M$. The last column uses the closer mode in units of its damping width.}',r'\begin{tabular}{llccrcr}',r'\hline',r'Geometry & $u$ & $M\omega_g$ & $M\omega_e$ & $M\omega_{\rm peak}$ & Mode & $\Delta_{\rm QNM}$\\',r'\hline']
    for p in ('polar','axial'):
        tex.append(r'\multicolumn{7}{l}{\textit{'+p.title()+r'}}\\')
        for m in names:
            for u in (.6,.9,.97):
                sel='model==@m and parity==@p and u==@u'
                r=q.query(sel).iloc[0]
                s=g.query(sel)
                pk=peak.query(sel).peak.to_numpy()
                assert len(pk)==2
                values=[]
                for f in pk:
                    e=(s.wr-f).abs()/s.damping
                    both=s.assign(detuning=e).pivot(index=['dx','start','rank'],columns='branch',values='detuning')
                    assert both.shape==(27,2) and not both.isna().any().any()
                    values.extend(both.min(axis=1))
                rows.append(dict(geometry=names[m],parity=p,regularization_ratio=u,peak_omega_M=r.refined,
                                 omega_g_R_M=r.G_wr,damping_g_M=r.G_damping,omega_e_R_M=r.E_wr,damping_e_M=r.E_damping,
                                 mode=r.mode_delta.lower(),damping_width_offset=r.min_delta,td_min=min(values),td_max=max(values),
                                 crosses_one=min(values)<1<max(values)))
                fields=[names[m] if u==.6 else '',f'{u:.2f}',f'${r.G_wr:.4f}-{r.G_damping:.4f}i$',f'${r.E_wr:.4f}-{r.E_damping:.4f}i$',f'{r.refined:.4f}',r.mode_delta.lower(),f'{r.min_delta:.3f}']
                tex.append(' & '.join(fields)+r' \\')
    tex.extend([r'\hline',r'\end{tabular}',r'\end{table}'])
    out=ROOT.parent/'tables'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'Table_07_qnm_proximity.csv',index=False)
    (out/'Table_07_qnm_proximity.tex').write_text('\n'.join(tex)+'\n')
if __name__=='__main__':export_modes()
