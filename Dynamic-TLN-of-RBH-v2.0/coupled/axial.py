"""Stable finite-frequency axial coefficients and radial/frequency controls."""
from rapid import basis, fitT, grid, models, master
from stable import impedance, scaled_response
import numpy as np
import pandas as pd

def scan(m,u):
    q=u*master.extremal_charge(m,1.)
    model=master.build_model(m,q)
    w=np.array([.0005,.001,.002,.004])
    r=np.arange(9.,17.)
    imp=impedance(model,'axial',w,r)
    old=26 if m=='fan_wang' else 22
    orders=[(34,3),(old,3)]
    if u in (0.,.9,.99): orders.extend([(old,2),(old,4),(30,3),(34,4)])
    for N,K in orders:
        c,e,_=basis(m,'axial',q,N,K,7,.52)
        T=np.diag([.5,1.,-2.,1.])
        for tag,transform in [('exact',T),('fit',fitT(m,'axial',q,model,c,e))]:
            a=scaled_response(model,'axial',c,e,r,w,transform,imp)
            X=np.stack([r**0,(r/16)**(2*K+2),1/r**2],axis=1)
            for first in (10,9):
                mask=r%2==first%2
                kappa=a[:,mask]@np.linalg.pinv(X[mask])[0]
                for f,k in zip(w,kappa):
                    yield dict(model=m,parity='axial',u=u,w=f,N=N,power=2*K,start=first,
                               normalization=tag,delta=k*f**2,kappa=k)

def main():
    rows=[]
    for u in [0.]+grid+[.97]:
        for m in (models if u else ['bardeen']):
            rows.extend(scan(m,u))
            print('axial',m,u,flush=True)
    pd.DataFrame(rows).to_csv('data/axial_orders.csv',index=False)

if __name__=='__main__':main()
