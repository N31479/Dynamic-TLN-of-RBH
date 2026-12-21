"""Two initial channels, two readouts. No pole seeds are used."""
from realaxis import *
from scipy.integrate import solve_ivp
lib.pulse.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ptr]*3
def waves(m,p,u,spacing,dist=25):
    model=background(m,u);h=master.outer_horizon(model)
    def stop(t,r):return r[0]-180
    stop.terminal=True
    sol=solve_ivp(lambda t,r:model.f(r),(0,1500),[h+1.e-8],events=stop,dense_output=True,rtol=1e-11,atol=1e-13,max_step=.35)
    L=sol.t[-1];x=np.linspace(0,L,int(L/spacing)+1);dx=x[1]
    r=sol.sol(x)[0];W=model.f(r)[:,None,None]*master.potential_matrix(model,p,r)
    peak=np.argmax(np.linalg.eigvalsh(W)[:,1])
    obs=np.argmin(abs(x-x[peak]-dist))
    initial=np.exp(-((x-x[peak]-12)/3)**2)
    steps=int(155/(.45*dx));dt=155/steps
    a=np.empty((steps,4));lib.pulse(len(x),steps,int(obs),dt,dx,W.ctypes.data,initial.ctypes.data,a.ctypes.data)
    return dt*np.arange(1,steps+1),a,r[obs],abs(W[obs,0,1])/np.sqrt(W[obs,0,0]*W[obs,1,1])
def pencil(t,Y):
    t=t-t[0];n=len(t)//3
    H=np.lib.stride_tricks.sliding_window_view(Y,n+1,axis=0).reshape(-1,n+1)
    A=H[:,:-1];B=H[:,1:]
    U,s,V=la.svd(A,full_matrices=False)
    for rank in [4,6,8]:
        z=la.eigvals((U[:,:rank].T@B@V[:rank].T)/s[:rank])
        freq=np.log(z.astype(complex))/t[1]
        E=np.exp(np.outer(t,freq));amps=la.lstsq(E,Y)[0]
        err=la.norm(E@amps-Y)/la.norm(Y)
        for j,a in enumerate(freq):
            if not (.2<a.imag<1.2 and -.2<a.real<0):continue
            g=ratio=np.nan
            if Y.shape[1]==4:
                vec,d,_=la.svd(amps[j].reshape(2,2))
                g=abs(vec[0,0])**2;ratio=d[1]/d[0]
            yield dict(rank=rank,wr=a.imag,damping=-a.real,residual=err,grav=g,s2_s1=ratio)
if __name__=='__main__':
    rows=[]
    for m in models:
        for p in parities:
            for u in [.05,.2,.4,.6,.9,.97]:
                for dx,dist in [(.1,25),(.06,25),(.08,35)]:
                    t,a,r,mix=waves(m,p,u,dx,dist)
                    for t0 in [45,55,65]:
                        start=t0+dist-25
                        ids=np.where((t>=start)&(t<=start+75))[0][::round(.36/t[0])]
                        for col in (range(5) if dx==.1 and t0<65 else [4]):
                            for res in pencil(t[ids],a[ids] if col==4 else a[ids,col,None]):
                                rows.append(dict(model=m,parity=p,u=u,dx=dx,dist=dist,r=r,mix=mix,start=start,channel=['gg','ge','eg','ee','joint'][col],**res))
                print(m,p,u,flush=True)
            write('pencils',rows)
