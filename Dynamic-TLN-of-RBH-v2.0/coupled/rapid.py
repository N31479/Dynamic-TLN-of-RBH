"""Independent regular horizon integration, exact and fitted normalizations."""
from low import *
from series import coefficients,branch
from scipy.integrate import solve_ivp
from scipy.linalg import block_diag
def basis(m,p,q,N,K,J,rho):
    (f2,ffp,V11,V12,V22),op=coefficients(m,p,q,rho)
    V=np.array([[V11,V12],[V12,V22]]).transpose(2,0,1)
    nu=(np.sqrt(1+4*V[4].diagonal())-1)/2
    E=np.r_[-2*(nu+1),2*nu]
    C=np.zeros((4,K+1,N+1,J+1,2))
    C[:,0,0,0,:]=np.tile(np.eye(2),(2,1))
    j=np.arange(1,J+1);D=np.diag(j.astype(float),1)
    for a,s in enumerate(E):
        c=C[a]
        for k in range(K+1):
            R=np.zeros_like(c[k]) if not k else c[k-1].copy()
            for n in range(N+1):
                e=s-4*k+n
                L=D+e*np.eye(J+1)
                L2=.25*L@(L+2*np.eye(J+1))
                if k+n:
                    for i in [0,1]:
                        B=L2-V[4,i,i]*np.eye(J+1)
                        if abs(B[0,0])<1e-9:
                            B[np.diag_indices(J+1)]=0
                            assert abs(R[n,-1,i])<1e-7*(1+np.linalg.norm(R[n]))
                            c[k,n,1:,i]=np.linalg.solve(B[:-1,1:],-R[n,:-1,i])
                        else:c[k,n,:,i]=np.linalg.solve(B,-R[n,:,i])
                b=c[k,n];length=N-n
                to=R[n+1:]
                to+=f2[1:length+1,None,None]*(L2@b)
                to-=.5*ffp[3:length+3,None,None]*(L@b)
                to-=b@V[5:length+5]
    return C,E,op
def waves(model,p,ws,r,offset):
    h=master.outer_horizon(model);freq=2j*ws[:,None,None]
    first=master.potential_matrix(model,p,h)/(model.fp(h)-freq)
    Y=np.stack((np.eye(2)+offset*first,first))
    def rhs(x,y):
        v,d=y.reshape(Y.shape)
        return np.stack((d,(master.potential_matrix(model,p,x)@v-(model.fp(x)-freq)*d)/model.f(x))).ravel()
    sol=solve_ivp(rhs,(h+offset,r.max()),Y.ravel(),method='DOP853',rtol=3e-14,atol=3e-16,max_step=.2,t_eval=r)
    assert sol.success
    y,d=sol.y.reshape(*Y.shape,len(r))
    d-=.5*freq[:,:,:,None]*y/model.f(r)
    return np.concatenate([y,d],axis=1).transpose(0,3,1,2)
def outer(C,E,r,ws):
    k,n,j=np.indices(C.shape[1:4]);t=r**(-.5)
    A=np.zeros((len(ws),len(r),4,4))
    for a,s in enumerate(E):
        e=s-4*k+n
        for l,v in enumerate(t):
            L=np.log(v)
            poly=v**e*L**j
            b=np.stack((poly,-.5*v*v*poly*(e+j/L)))
            values=np.einsum('xknj,knjc->kxc',b,C[a]).reshape(len(b[0]),4)
            A[:,l,:,a]=ws[:,None]**(2*np.arange(len(values)))@values
    return A
def fitT(m,p,q,model,C,E):
    if m=='bardeen' and p=='polar':return np.diag([1/6,1,1,1])
    r=np.array([60.,80.,100.,120.,160.])
    vals=outer(C,E,r,np.array([0.]))[0]
    X=np.stack([r**0,1/r,1/r**2],axis=1)
    def fit(y):return np.linalg.lstsq(X,y,rcond=None)[0][0]
    root=np.sqrt(model.lagrangian_f(r))[:,None]
    if p=='axial':
        g=model.f(r)[:,None]*(vals[:,0]+r[:,None]*vals[:,2])/2
        el=vals[:,1] if m=='bardeen' else vals[:,1]/(4*root)
        powers=[3,-2]
    else:
        from rbh_polar_metric_reconstruction import reconstruct_h0
        g=-model.f(r)[:,None]*reconstruct_h0(model,0,r,vals[:,:2],vals[:,2:]).real
        el=vals[:,1]/(2*root)+q*vals[:,0]/(2*r[:,None])
        powers=[2,-3]
    blocks=[]
    for i,b in zip([0,2],powers):
        v=np.stack([fit(g[:,i:i+2]/r[:,None]**b),fit(el[:,i:i+2]/r[:,None]**(-E[i+1]/2+int(m=='hayward')))])
        if m=='bardeen' or (p=='polar' and m=='hayward'):v=np.diag(v.diagonal())
        blocks.append(np.linalg.inv(v))
    return block_diag(*blocks)
def solve(m,p,u,check=False):
    q=u*master.extremal_charge(m,1.);model=master.build_model(m,q)
    N,K,J=(18,2,5) if p=='polar' else (26 if m=='fan_wang' else 22,3,5 if m=='bardeen' else 6)
    if check:N+=4;K+=1;J+=1
    c,e,op=basis(m,p,q,N,K,J,.48 if check else .52)
    T=fitT(m,p,q,model,c,e)
    ws=np.array([0.,.0005,.001,.002,.004]);r=np.arange(9.,17.)
    H=waves(model,p,ws,r,5e-7 if check else 2e-6)
    A=outer(c,e,r,ws)
    path=Path('fast')/f'{m}_{p}_{u:g}{"_check" if check else ""}.npz'
    exact=np.diag([1/6,1,1,1]) if p=='polar' else np.diag([.5,1,-2.,1])
    def amps(T):
        B=A@T;scale=np.linalg.norm(B,axis=2)
        Z=np.linalg.solve(B/scale[:,:,None,:],H)/scale[:,:,:,None]
        return (Z[:,:,2:]@np.linalg.inv(Z[:,:,:2]))[:,:,:,0]
    np.savez(path,ws=ws,r=r,c=c,e=e,q=q,transform=T,exact=exact,amps=amps(T),exactamps=amps(exact),order=K,N=N)
    print(path,flush=True)
if __name__=='__main__':
    Path('fast').mkdir(exist_ok=True)
    for u in [0.]+grid+[.97]:
        for p in parities:
            for m in models if u else ['bardeen']:
                solve(m,p,u)
                if u in [0.,.9,.99]:solve(m,p,u,True)
