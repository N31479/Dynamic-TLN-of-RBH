"""Finite-frequency matrix impedance with explicitly scaled even and odd parts."""
import numpy as np
from scipy.integrate import solve_ivp
from rapid import master, outer

def impedance(model, p, w, r, offset=2e-6, rtol=3e-13, atol=3e-15, step=.16):
    h=master.outer_horizon(model)
    a=model.fp(h)
    I=np.eye(2)
    M=master.potential_matrix(model,p,h)
    f=model.f(h+offset)
    D=a*I+offset*M
    A=f*M@np.linalg.inv(D)
    w2=w[:,None,None]**2
    J=np.linalg.inv(D@D+4*w2*I)
    B=2*f*M@J-I
    C=-4*A@J
    Y=np.concatenate((A[None],B,C))
    n=len(w)
    def rhs(x,y):
        z=y.reshape(Y.shape)
        A=z[0]; B=z[1:n+1]; C=z[n+1:]
        f=model.f(x)
        V=master.potential_matrix(model,p,x)
        return np.concatenate(((V-A@A/f)[None],
             -(A@B+B@A+w2*(C@B+B@C))/f,
             (B@B-I-A@C-C@A-w2*(C@C))/f)).ravel()
    inner=solve_ivp(rhs,(h+offset,h+.035),Y.ravel(),method='DOP853',
                    rtol=2e-11,atol=2e-13)
    if not inner.success: raise RuntimeError(inner.message)
    sol=solve_ivp(rhs,(h+.035,r.max()),inner.y[:,-1],method='DOP853',
                  rtol=rtol,atol=atol,max_step=step,t_eval=r)
    if not sol.success: raise RuntimeError(sol.message)
    z=sol.y.reshape(*Y.shape,len(r)).transpose(0,3,1,2)
    return z[0],z[1:n+1],z[n+1:]

def scaled_response(model,p,c,e,r,w,T,imp):
    A,B,C=imp
    f=model.f(r)[:,None,None]
    w2=w[:,None,None,None]**2
    W0=outer(c[:,:1],e,r,np.array([0.]))[0]@T
    Wd=outer(c[:,1:],e-4,r,w)@T
    W=W0+w2*Wd
    F0=f*W0[:,2:]-A@W0[:,:2]
    F1=-B@W[:,:,:2]
    F2=f*Wd[:,:,2:]-A@Wd[:,:,:2]-C@W[:,:,:2]
    S0=-np.linalg.solve(F0[:,:,2:],F0[:,:,:2])
    E=F0[:,:,2:]+w2*F2[:,:,:,2:]
    O=F1[:,:,:,2:]
    Q=F2[:,:,:,:2]+F2[:,:,:,2:]@S0
    P=F1[:,:,:,:2]+O@S0
    # For response difference w^2 X+i w Y, solve the real block equations.
    X=np.linalg.solve(E+w2*O@np.linalg.solve(E,O),-Q-O@np.linalg.solve(E,P))
    return X[:,:,0,0]
