"""Compare regenerated quantities with the saved manuscript data."""
from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path(__file__).resolve().parent.parent
data = ROOT/'coupled/data'
reference = ROOT/'reference'
results = []

def compare(name,keys,columns,path=data):
    a=pd.read_csv(path/f'{name}.csv').set_index(keys).sort_index()
    b=pd.read_csv(reference/f'{name}.csv').set_index(keys).sort_index()
    assert a.index.equals(b.index), name
    for field,atol,rtol in columns:
        x=a[field].to_numpy()
        y=b[field].to_numpy()
        mask=np.isclose(x,y,atol=atol,rtol=rtol)
        ok=mask.all()
        if not ok:
            print(f'Failed rows for {name} / {field}:')
            print(pd.DataFrame({'calculated':x,'reference':y,'difference':x-y},index=a.index).loc[~mask].to_string())
        results.append(dict(file=name,column=field,max_absolute_difference=float(np.max(abs(x-y))),atol=atol,rtol=rtol,passed=bool(ok)))

compare('response',['model','parity','u','w'],[('kappa',.005,5e-4),('excess_matched',.008,5e-4)])
compare('polar_orders',['model','parity','u','w','N','power','start'],[('kappa',.005,5e-4)])
compare('axial_orders',['model','parity','u','w','N','power','start','normalization'],[('kappa',.005,5e-4)])
# Stricter cross-platform check for the cancellation-free primary response.
compare('response',['model','parity','u','w'],[('kappa',1e-6,0)])
compare('coefficients',['model','parity','u'],[('kappa_0.002',.005,5e-4),('kappa_0.004',.005,5e-4),('kappa0',1e-7,0)])
compare('hayward_reconstruction',['w','start'],[('S_real',1e-8,0),('D_real',1e-6,0),('delta_can_real',1e-8,1e-4),('delta_full_real',1e-8,1e-4)])
a=pd.read_csv(data/'competing_axial_peaks.csv').sort_values(['model','u','R','peak']).reset_index(drop=True)
b=pd.read_csv(reference/'competing_axial_peaks.csv').sort_values(['model','u','R','peak']).reset_index(drop=True)
assert a[['model','u','R']].equals(b[['model','u','R']])
for field,tol in [('peak',1e-6),('height',1e-5)]:
    error=float(abs(a[field]-b[field]).max())
    results.append(dict(file='competing_axial_peaks',column=field,max_absolute_difference=error,atol=tol,rtol=0,passed=error<tol))
compare('Table_07_qnm_proximity',['geometry','parity','regularization_ratio'],[('damping_width_offset',1e-7,0),('td_min',1e-7,0),('td_max',1e-7,0)],ROOT/'tables')
compare('impedance_grid',['model','parity','u','start','eps'],[('kappa0',1e-7,0),('nu0',1e-9,0),('current_nu',1e-9,0)])
compare('poles',['model','parity','u','N','power','branch'],[('wr',1e-7,0),('damping',1e-7,0),('grav',1e-6,0)])
compare('mode_summary',['model','parity','u','branch'],[('wr',1e-7,0),('damping',1e-7,0),('td_wr',1e-6,0),('td_damping',1e-6,0)])
p=pd.read_csv(data/'polar_convergence.csv').query('N==34 and power==6')
err=float(abs(p.error).max())
results.append(dict(file='polar_convergence',column='intercept_error',max_absolute_difference=err,atol=.003,rtol=0,passed=err<.003))
# Independent zero-frequency impedance comparison.
g=pd.read_csv(data/'polar_orders.csv').query("N==34 and power==6 and w==.0005")
z=pd.read_csv(data/'impedance_grid.csv').query("parity=='polar' and eps==1e-7")
g=g.merge(z[['model','parity','u','start','kappa0']],on=['model','parity','u','start'],validate='one_to_one')
assert len(g)==74
err=float(abs(g.kappa-g.kappa0).max())
results.append(dict(file='polar_orders',column='independent_low_frequency_limit',max_absolute_difference=err,atol=1e-4,rtol=0,passed=err<1e-4))
# Axial low-frequency check is independent of the regenerated reference grid.
a0=pd.read_csv(data/'axial_orders.csv').query("N==34 and power==6 and w==.0005 and normalization=='exact'")
z0=pd.read_csv(data/'impedance_grid.csv').query("parity=='axial' and eps==1e-7")
a0=a0.merge(z0[['model','parity','u','start','kappa0']],on=['model','parity','u','start'],validate='one_to_one')
assert len(a0)==74
err=float(abs(a0.kappa-a0.kappa0).max())
results.append(dict(file='axial_orders',column='independent_low_frequency_limit',max_absolute_difference=err,atol=1e-4,rtol=0,passed=err<1e-4))
ac=pd.read_csv(data/'axial_convergence.csv').query("N==34 and power==6 and normalization=='exact'")
err=float(abs(ac.error).max())
results.append(dict(file='axial_convergence',column='intercept_error',max_absolute_difference=err,atol=1e-4,rtol=0,passed=err<1e-4))
h=pd.read_csv(data/'hayward_reconstruction.csv').query('w>=.002')
assert (h.delta_can_real>0).all() and (h.delta_full_real<0).all()
t=pd.read_csv(ROOT/'tables/Table_07_qnm_proximity.csv')
cross=t[t.crosses_one][['geometry','parity','regularization_ratio']]
assert set(cross.itertuples(index=False,name=None))=={('Bardeen','polar',.6),('Hayward','polar',.6),('Hayward','polar',.9),('Hayward','polar',.97),('Hayward','axial',.9),('Fan--Wang','axial',.6)}
for r in results: print(f"{'PASS' if r['passed'] else 'FAIL'} {r['file']} / {r['column']}: {r['max_absolute_difference']:.6g}")
print('\nPolar intercept errors at u=0.90:\n',p[['model','intercept','kappa0','error']].to_string(index=False))
print('\nAxial intercept errors at u=0.90:\n',ac[['model','intercept','kappa0','error']].to_string(index=False))
print('\nFan-Wang peak heights at R=1800:\n',a.query("model=='fan_wang' and R==1800")[['u','peak','height']].to_string(index=False))
print('\nSix detuning crossings:\n',cross.to_string(index=False))
(ROOT/'verification_report.json').write_text(json.dumps(results,indent=2)+'\n')
assert all(r['passed'] for r in results), 'One or more numerical comparisons failed.'
print('\nAll latest-revision numerical checks passed.')
