"""Export the final finite-frequency tables as CSV and LaTeX rows."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
data=ROOT/'coupled/data'; out=ROOT/'tables';out.mkdir(exist_ok=True)
names={'bardeen':'Bardeen','hayward':'Hayward','fan_wang':'Fan--Wang'}
c=pd.read_csv(data/'coefficients.csv').query('u==.9')
order=['polar','axial']
c=c.assign(porder=c.parity.map(dict(zip(order,range(2)))),morder=c.model.map(dict(zip(names,range(3))))).sort_values(['porder','morder'])
cols=['kappa_0.002','kappa_0.004','excess_matched_0.002','kappa0','delta_kappa0']
c[['model','parity','u']+cols].to_csv(out/'Table_03_canonical_coefficients.csv',index=False)
rows=[' & '.join([names[r.model],r.parity.title()]+[f'${r[k]:+.4f}$' for k in cols])+r' \\' for _,r in c.iterrows()]
(out/'Table_03_canonical_coefficients.tex').write_text('\n'.join(rows)+'\n')
a=pd.read_csv(data/'axial_convergence.csv').query("normalization=='exact'")
rows=[]; records=[]
for model,N in [('bardeen',22),('hayward',22),('fan_wang',26)]:
    q=a[(a.model==model)&(a.N==N)].sort_values('power')
    vals=q['0.004'].to_numpy()*16
    ratios=q.ratio.to_numpy()
    rows.append(' & '.join([names[model]]+[f'{x:+.5f}' for x in vals]+[f'{x:.3f}' for x in ratios])+r' \\')
    records.append(dict(model=model,N=N,**{f'delta_1e6_power{n}':v for n,v in zip([4,6,8],vals)},**{f'ratio_power{n}':v for n,v in zip([4,6,8],ratios)}))
pd.DataFrame(records).to_csv(out/'Table_04_axial_frequency_order.csv',index=False)
(out/'Table_04_axial_frequency_order.tex').write_text('\n'.join(rows)+'\n')
pd.read_csv(data/'coefficients.csv').query('u==.9')[['model','parity','nu0','current_nu','vacuum_nu','reduction_percent']].to_csv(out/'Table_06_dissipation.csv',index=False)
