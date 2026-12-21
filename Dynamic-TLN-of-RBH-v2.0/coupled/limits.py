"""Differentiate the horizon problem and the two-channel matching system at zero."""
from rapid import *
from poles import write
def calc(path):
    d=np.load(path)
    m,p,u=path.stem.replace('_check','').rsplit('_',2)
    model=master.build_model(m,float(d['q']))
    h=master.outer_horizon(model);off=5e-7 if 'check' in path.stem else 2e-6
    first=np.array([master.potential_matrix(model,p,h)*2**i/model.fp(h)**(i+1) for i in range(3)])
    Y=first*off;Y[0]+=np.eye(2)
    def rhs(x,y):
        y,g=y.reshape(2,3,2,2)
        z=master.potential_matrix(model,p,x)@y-model.fp(x)*g
        z[1:]+=2*g[:2]
        return np.stack((g,z/model.f(x))).ravel()
    r=d['r'];sol=solve_ivp(rhs,(h+off,16),np.stack((Y,first)).ravel(),method='DOP853',rtol=3e-14,atol=3e-16,max_step=.15,t_eval=r)
    assert sol.success
    y,g=sol.y.reshape(2,3,2,2,len(r));g[1:]-=y[:2]/model.f(r)
    H=np.concatenate((y,g),axis=1).transpose(0,3,1,2)
    e=d['e'];C=d['c'];B0=outer(C[:,:1],e,r,np.array([0.]))[0]
    B2=-outer(C[:,1:2],e-4,r,np.array([0.]))[0]
    for norm in ['exact','fit']:
        T=d['exact' if norm=='exact' else 'transform']
        a,b,c=np.linalg.solve((B0@T)[None],H)
        c-=np.linalg.solve(B0@T,B2@T@a)
        inv=np.linalg.inv(a[:,:2]);R=a[:,2:]@inv
        U=(b[:,2:]-R@b[:,:2])@inv
        W=(c[:,2:]-R@c[:,:2]-U@b[:,:2])@inv
        sign=-1 if p=='polar' else 1
        # Static unit master source has horizon weights inv[:, :, 0]/T[0,0].
        flux=-np.sum((inv[:,:,0]/T[0,0])**2,axis=1)/5/(6 if p=='polar' else 4)
        for start in [9,10]:
            mask=r%2==start%2
            X=np.stack([r**0,(r/16)**(2*int(d['order'])+2),1/r**2],axis=1)
            L=np.linalg.pinv(X[mask])[0]
            yield dict(model=m,parity=p,u=float(u),normalization=norm,start=start,check='check' in path.stem,
               kappa0=-sign*L@W[mask,0,0],nu0=sign*L@U[mask,0,0],current_nu=L@flux[mask])
if __name__=='__main__':
    rows=[row for f in sorted(Path('fast').glob('*.npz')) for row in calc(f)]
    write('static_derivatives',rows)
