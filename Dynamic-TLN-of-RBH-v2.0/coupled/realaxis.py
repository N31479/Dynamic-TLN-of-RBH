"""Real frequency comparison in the supplied jhat/yhat convention."""
from poles import *
import ctypes as ct
lib=ct.CDLL('./evolve.so')
ptr=ct.c_void_p
lib.scatter.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr]
def response(m,p,u,w,R=300.,offset=2e-5,step=.035):
    model=background(m,u);h=master.outer_horizon(model)
    w=np.ascontiguousarray(w,float)
    # Variable step bounded in both log radius and phase.
    a=np.geomspace(offset,R-h,1001)
    phase=a/model.f(h+a)*max(w)
    t=np.log(a);length=np.cumsum(np.r_[0,np.diff(t)*np.maximum(phase[1:],3.)])
    grid=np.interp(np.linspace(0,length[-1],int(length[-1]/step)+2),length,t)
    dt=np.diff(grid);delta=np.exp(np.stack((grid[:-1],grid[:-1]+dt/2,grid[1:]),axis=1).ravel())
    r=h+delta;V=master.potential_matrix(model,p,r)
    z=np.ascontiguousarray(np.column_stack((1/model.f(r),V[:,0,0],V[:,0,1],V[:,1,1]))*(delta*np.repeat(dt,3))[:,None])
    first=master.potential_matrix(model,p,h)/(model.fp(h)-2j*w[:,None,None])
    H=np.eye(2)+offset*first
    Y=np.ascontiguousarray(np.concatenate([H,model.f(h+offset)*first-1j*w[:,None,None]*H],axis=2))
    lib.scatter(len(dt),len(w),w.ctypes.data,z.ctypes.data,Y.ctypes.data)
    out=[]
    ell=.5*(np.sqrt(1+4*R**2*V[-1,1,1])-1)
    for om,y in zip(w,Y):
        J=np.zeros((4,4))
        for j,l in enumerate((2.,ell)):
            a,b,c,d=master._riccati_pair(l,om*master._asymptotic_tortoise(R,1.))
            J[j,j],J[j+2,j],J[j,j+2],J[j+2,j+2]=a,om*b,c,om*d
        A=np.linalg.solve(J,y.T);out.append((A[2:]@np.linalg.inv(A[:2]))[0,0])
    return np.array(out)
def peaks(m,p,u):
    W=np.arange(16,225)/160
    ref=[];points=[]
    for R,offset,step in [(300.,2e-5,.035),(450.,1e-5,.024),(900.,5e-6,.018),(1800.,2.5e-6,.014)]:
        w=W if R<=450 else ref[-1]['peak']+.0005*np.arange(-24,25)
        val=response(m,p,u,w,R,offset,step)
        for a,b in zip(w,val):points.append(dict(model=m,parity=p,u=u,R=R,w=a,re=b.real,im=b.imag,mag=abs(b)))
        i=np.argmax(abs(val));assert 0<i<len(w)-1
        x=w[i]+.00025*np.arange(-20,21)
        y=response(m,p,u,x,R,offset,step)
        for a,b in zip(x,y):points.append(dict(model=m,parity=p,u=u,R=R,w=a,re=b.real,im=b.imag,mag=abs(b)))
        j=np.argmax(abs(y));assert 0<j<len(y)-1
        l,k,r=abs(y[j-1:j+2]);pk=x[j]+.000125*(l-r)/(l+r-2*k)
        ref.append(dict(model=m,parity=p,u=u,R=R,peak=pk,mag=k,step=step,offset=offset))
    return ref,points
if __name__=='__main__':
    rows=[];samples=[]
    for p in parities:
        for m in ['fan_wang','hayward','bardeen']:
            for u in [.97,.9,.6]:
                a,b=peaks(m,p,u);rows+=a;samples+=b;print(m,p,u,[v['peak'] for v in a],flush=True)
                write('peaks',rows)
    write('scattering',samples)
