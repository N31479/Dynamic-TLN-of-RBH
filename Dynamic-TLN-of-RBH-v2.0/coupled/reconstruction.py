"""Hayward polar decomposition in the same basis as the conservative scan."""
from rapid import master,basis,waves,outer
from series import branch
import numpy as np
import pandas as pd

def reconstruct():
    m,p='hayward','polar'
    q=.9*master.extremal_charge(m,1.)
    model=master.build_model(m,q)
    w=np.array([0.,.0005,.001,.002,.004])
    r=np.arange(9.,17.)
    H=waves(model,p,w,r,2e-6)
    c,e,op=basis(m,p,q,34,3,7,.52)
    T=np.diag([1/6,1.,1.,1.])
    B=outer(c,e,r,w)@T
    scale=np.linalg.norm(B,axis=2)
    Z=np.linalg.solve(B/scale[:,:,None,:],H)/scale[:,:,:,None]
    a=(Z[:,:,2:]@np.linalg.inv(Z[:,:,:2]))[:,:,:,0]
    # Reverse the common metric sign so that S(0) = 1.
    L=-np.array([branch(c,e,op,f,p) for f in w])@T
    X=np.stack([r**0,(r/16)**8,1/r**2],axis=1)
    rows=[]
    for first in (10,9):
        mask=r%2==first%2
        weight=np.linalg.pinv(X[mask])[0]
        A=np.einsum('r,wrc->wc',weight,a[:,mask])
        v=np.column_stack((np.ones(len(w)),np.zeros(len(w)),A))
        S,D=np.einsum('wij,wj->iw',L,v)
        y=D/S
        sep=L[:,1]*v
        for i,f in enumerate(w):
            parts=dict(cg=A[i,0],ce=A[i,1],S=S[i],Dgs=sep[i,0],cgDgr=sep[i,2],ceDer=sep[i,3],D=D[i],q=y[i],
                       delta_can=A[0,0]-A[i,0],delta_full=y[0]-y[i])
            rows.append(dict(w=f,start=first,**{k+'_'+s:getattr(val,s) for k,val in parts.items() for s in ['real','imag']}))
    d=pd.DataFrame(rows)
    d.to_csv('data/hayward_reconstruction.csv',index=False,float_format='%.16g')
    print(d.query('start==10').T.to_string(float_format='%.12g'))
if __name__=='__main__':reconstruct()
