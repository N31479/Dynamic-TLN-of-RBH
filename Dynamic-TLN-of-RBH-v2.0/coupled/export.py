"""Join the finite frequency and limiting data without mixing their normalizations."""
from vacuum import ax,pol
import pandas as pd
key=['model','parity','u']
a=pd.read_csv('data/impedance_grid.csv').query('start==10 and eps==1e-7').copy()
a['schwarzschild']=a.parity.map({'polar':float(pol),'axial':float(ax)})
a['delta_kappa0']=a.kappa0-a.schwarzschild
a['vacuum_nu']=a.parity.map({'polar':-32/15,'axial':-16/5})
a['reduction_percent']=100*(1-a.nu0/a.vacuum_nu)
a=a[key+['kappa0','schwarzschild','delta_kappa0','nu0','current_nu','vacuum_nu','reduction_percent']]
b=pd.read_csv('data/response.csv')
for w in [.002,.004]:
    a=a.merge(b[b.w==w][key+['kappa','excess_matched']].rename(columns={x:x+'_'+str(w) for x in ['kappa','excess_matched']}),on=key,validate='one_to_one')
a.sort_values(['parity','model','u']).to_csv('data/coefficients.csv',index=False)
