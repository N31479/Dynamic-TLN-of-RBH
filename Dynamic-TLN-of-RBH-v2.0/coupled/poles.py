"""Compactified hyperboloidal quadratic eigenproblem in the two master fields."""
import numpy as np
import scipy.linalg as la
from low import master, models, parities
import csv
def write(name,rows):
    with open('data/'+name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def background(m,x):return master.build_model(m,x*master.extremal_charge(m,1.))
def spectrum(m,p,u,n,power=2):
    model=background(m,u);h=master.outer_horizon(model)
    j=np.arange(n+1);x=np.sin(np.pi*j/(2*n))**2
    c=(-1.)**j;c[[0,-1]]*=2
    D=(c[:,None]/c)/(x[:,None]-x+np.eye(n+1));D-=np.diag(D.sum(1))
    z=x*x
    r=h/np.maximum(z,1e-10)
    f=model.f(r);f[-1]=0
    fp=model.fp(r)
    V=master.potential_matrix(model,p,r)*r[:,None,None]**2
    g=1-2*z**power
    # Multiply the regular equation by 2x after the substitution z=x^2.
    A=(f*x**3/2)[:,None]*(D@D)+(1.5*z*f-h*fp)[:,None]*D
    B=-2*h*g[:,None]*D+np.diag(4*h*power*x*z**(power-1))
    C=8*h*h*x*z**(power-2)*(1-z**power)/np.where(f==0,1,f)
    C[-1]=8*h*power/fp[-1]
    A=np.kron(A,np.eye(2))-la.block_diag(*list(2*x[:,None,None]*V))
    B=np.kron(B,np.eye(2));C=np.diag(np.repeat(C,2))
    # lambda = -i omega, A - lambda B - lambda^2 C = 0
    I=np.eye(len(A));O=0*I
    Lam,U=la.eig(np.block([[O,I],[A,-B]]),np.block([[I,O],[O,C]]))
    roots=[]
    for k in np.where((Lam.imag<-.2)&(Lam.imag>-1.2)&(Lam.real<-.02)&(Lam.real>-.18))[0]:
        w=1j*Lam[k];y=U[:len(A),k];y/=la.norm(y)
        grav=abs(y[0])**2/la.norm(y[:2])**2
        err=la.norm((A+1j*w*B+w*w*C)@y)/(la.norm(A@y)+abs(w)*la.norm(B@y)+abs(w)**2*la.norm(C@y))
        roots.append((float(w.real),float(-w.imag),float(grav),float(err)))
    return sorted(roots)
if __name__=='__main__':
    rows=[]
    for p in parities:
        for m in models:
            for u in [.0001,.05,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.93,.95,.97]:
                for n,power in [(36,2),(52,2),(70,2),(64,3)]:
                    roots=spectrum(m,p,u,n,power)
                    if len(roots)!=2: print('inspect',m,p,u,n,roots,flush=True)
                    for i,(wr,d,g,e) in enumerate(roots):
                        rows.append(dict(model=m,parity=p,u=u,N=n,power=power,branch=i,wr=wr,damping=d,grav=g,residual=e))
                print(m,p,u,roots,flush=True)
            write('poles',rows)
