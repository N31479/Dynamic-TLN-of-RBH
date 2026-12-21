"""Independent impedance expansion. No subtraction of nearby frequencies."""
from limits import *
def test(m,p,u,eps):
    q=u*master.extremal_charge(m,1.);model=master.build_model(m,q)
    h=master.outer_horizon(model);a=model.fp(h)
    c,e,_=basis(m,p,q,34,1,5,.54)
    r=np.arange(9.,17.)
    T=np.diag([1/6,1,1,1]) if p=='polar' else np.diag([.5,1,-2.,1])
    M=master.potential_matrix(model,p,h)
    I=np.eye(2)
    init=np.stack((eps*M,-I+eps*M*2/a,eps*M*4/a**2,I-eps*M/a))
    def rhs(x,z):
        A,B,C,D=z.reshape(4,2,2);f=model.f(x)
        return np.stack([master.potential_matrix(model,p,x)-A@A/f,-(A@B+B@A)/f,
                         (I-B@B-A@C-C@A)/f,-D@A/f]).ravel()
    inner=solve_ivp(rhs,(h+eps,h+.035),init.ravel(),method='DOP853',rtol=1e-11,atol=2e-13)
    assert inner.success
    sol=solve_ivp(rhs,(h+.035,16),inner.y[:,-1],method='DOP853',rtol=5e-14,atol=2e-16,max_step=.18,t_eval=r)
    assert sol.success
    A,B,C,D=sol.y.reshape(4,2,2,-1).transpose(0,3,1,2)
    V=outer(c[:,:1],e,r,np.array([0.]))[0]@T
    W=-outer(c[:,1:2],e-4,r,np.array([0.]))[0]@T
    def F(v):return model.f(r)[:,None,None]*v[:,2:]-A@v[:,:2]
    X=F(V);Y=-B@V[:,:2];Z=F(W)-C@V[:,:2]
    R=np.linalg.inv(X[:,:,2:]);S=-R@X[:,:,:2]
    P=-R@(Y[:,:,:2]+Y[:,:,2:]@S)
    Q=-R@(Z[:,:,:2]+Z[:,:,2:]@S+Y[:,:,2:]@P)
    hor=D@(V[:,:2,:2]+V[:,:2,2:]@S)
    flux=-np.sum((hor[:,:,0]/T[0,0])**2,axis=1)/5/(6 if p=='polar' else 4)
    sign=-1 if p=='polar' else 1
    for start in [9,10]:
        mask=r%2==start%2
        design=np.stack([r**0,(r/16)**(6 if p=='polar' else 8),1/r**2],axis=1)
        L=np.linalg.pinv(design[mask])[0]
        yield dict(model=m,parity=p,u=u,start=start,eps=eps,kappa0=-sign*L@Q[mask,0,0],
          nu0=sign*L@P[mask,0,0],current_nu=L@flux[mask],identity_error=np.max(abs(B+D.transpose(0,2,1)@D)))
if __name__=='__main__':
    rows=[]
    for u in [0.,.9,.99]+[x for x in grid+[.97] if x not in [.9,.99]]:
        for p in parities:
            for m in (models if u else ['bardeen']):
                for eps in ([1e-6,1e-7] if u in [0.,.9,.99] else [1e-7]):
                    rows.extend(test(m,p,u,eps))
                    print(rows[-1],flush=True)
        write('impedance_grid',rows)
