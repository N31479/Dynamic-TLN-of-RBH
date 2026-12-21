"""Test the stable extraction against reduced FFT precision and solver controls."""
import numpy as np
from rapid import basis, master
from stable import impedance, scaled_response
from pathlib import Path
import pandas as pd
import series
def test(p='polar'):
    # Evaluate coefficients with float64, the long-double precision of some platforms.
    source=Path(series.__file__).read_text().replace('np.longdouble','np.float64')
    import types
    alt=types.ModuleType('series_float64')
    exec(compile(source,'series_float64','exec'),alt.__dict__)
    r=np.arange(9.,17.); w=np.array([.0005,.001,.002,.004]); T=np.diag([1/6,1.,1.,1.]) if p=='polar' else np.diag([.5,1.,-2.,1.])
    sign=-1 if p=='polar' else 1
    import rapid
    rows=[]
    for m,u in [('fan_wang',.99),('fan_wang',.97),('fan_wang',.95),('bardeen',.99),('bardeen',.97),('hayward',.9),('bardeen',0.)]:
        q=u*master.extremal_charge(m,1.);model=master.build_model(m,q)
        imp=impedance(model,p,w,r)
        c,e,_=basis(m,p,q,34,3,7,.52)
        x=scaled_response(model,p,c,e,r,w,T,imp)
        rapid.coefficients=alt.coefficients
        c,e,_=basis(m,p,q,34,3,7,.52)
        y=scaled_response(model,p,c,e,r,w,T,imp)
        rapid.coefficients=series.coefficients
        c,e,_=basis(m,p,q,34,3,7,.52)
        x2=scaled_response(model,p,c,e,r,w,T,impedance(model,p,w,r,offset=1e-7,rtol=5e-14,atol=1e-16,step=.09))
        D=np.stack([r**0,(r/16)**8,1/r**2],axis=1)
        for start in [9,10]:
            mask=r%2==start%2; L=np.linalg.pinv(D[mask])[0]
            for f,j,k,l in zip(w,sign*x[:,mask]@L,sign*y[:,mask]@L,sign*x2[:,mask]@L):
                rows.append(dict(model=m,u=u,w=f,start=start,kappa=j,float64=k,alternate_controls=l,
                                 precision_difference=k-j,control_difference=l-j))
        print(m,u, max(abs(rows[-i]['precision_difference']) for i in range(1,9)),max(abs(rows[-i]['control_difference']) for i in range(1,9)),flush=True)
    pd.DataFrame(rows).to_csv(f'data/{p}_precision_checks.csv',index=False)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',choices=['polar','axial'],default='polar')
    test(parser.parse_args().parity)
