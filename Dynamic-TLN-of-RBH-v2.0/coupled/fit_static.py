"""Recompute the static fits while retaining the published comparison coefficients."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
path=Path('data/all_models_static_fits.json')
fits=json.loads(path.read_text())
d=pd.read_csv('data/all_models_static_direct.csv')
for key,fit in fits.items():
    model,parity=key.rsplit('_',1)
    a=d[(d.model==model)&(d.parity==parity)&(d.ell_over_ell_ext>=(.15 if key=="bardeen_polar" else .1))&(d.ell_over_ell_ext<=.95)]
    for stem,powers,lim in [('fit',fit['fit_powers'],.95),('small_ell',fit['small_ell_powers'],.3)]:
        v=a[a.ell_over_ell_ext<=lim]
        X=np.column_stack([v.ell_over_M.to_numpy()**p for p in powers])
        y=v.k2_static_direct.to_numpy()
        c=np.linalg.lstsq(X,y,rcond=None)[0]
        fit[stem+'_coefficients']=c.tolist()
        fit[stem+'_rms']=float(np.sqrt(np.mean((X@c-y)**2)))
path.write_text(json.dumps(fits,indent=2)+'\n')
