"""Conservative polar scan, with independent radial and frequency controls."""
from rapid import basis, grid, models, master
from stable import impedance, scaled_response
import numpy as np
import pandas as pd
from pathlib import Path

def scan(m,u):
    q=u*master.extremal_charge(m,1.)
    model=master.build_model(m,q)
    w=np.array([.0005,.001,.002,.004])
    r=np.arange(9.,17.)
    imp=impedance(model,'polar',w,r)
    orders=[(34,3)]
    if u==.9 or u==0: orders+=[(18,2),(18,3),(26,3),(30,3),(34,4)]
    for N,K in orders:
        c,e,_=basis(m,'polar',q,N,K,7,.52)
        a=scaled_response(model,'polar',c,e,r,w,np.diag([1/6,1.,1.,1.]),imp)
        X=np.stack([r**0,(r/16)**(2*K+2),1/r**2],axis=1)
        for first in (10,9):
            sel=r%2==first%2
            kappa=-a[:,sel]@np.linalg.pinv(X[sel])[0]
            for f,k in zip(w,kappa):
                yield dict(model=m,parity='polar',u=u,w=f,N=N,power=2*K,start=first,
                           normalization='exact',delta=k*f**2,kappa=k)

def main():
    rows=[]
    for u in [0.]+grid+[.97]:
        for m in (models if u else ['bardeen']):
            rows.extend(scan(m,u))
            print('polar',m,u,flush=True)
    p=pd.DataFrame(rows)
    p.to_csv('data/polar_orders.csv',index=False)
    ref=pd.read_csv('data/impedance_grid.csv').query("u==.9 and start==10 and eps==1e-7")[['model','parity','kappa0']]
    pair=p.query('u==.9 and start==10 and w>=.002').pivot(index=['model','parity','N','power'],columns='w',values='kappa').reset_index()
    pair['intercept']=(4*pair[.002]-pair[.004])/3
    pair=pair.merge(ref,on=['model','parity'])
    pair['error']=pair.intercept-pair.kappa0
    pair.to_csv('data/polar_convergence.csv',index=False)
    print(pair.to_string(index=False))
if __name__=='__main__':main()
