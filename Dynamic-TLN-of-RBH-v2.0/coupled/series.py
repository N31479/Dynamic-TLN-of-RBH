"""Coefficient extraction in t=r^(-1/2), including the reconstructed metric."""
import numpy as np
from scipy.fft import fft
def coefficients(m,p,q,rho=.52):
    n=256
    t=np.longdouble(rho)*np.exp(2j*np.arccos(np.longdouble(-1))*np.arange(n)/n)
    x=t*t
    q=np.longdouble(q)
    if m=='bardeen':
        d=1+q*q*x*x;mass=d**(-1.5);L=3*q*q*x**5*d**(-2.5)
        root=np.sqrt(np.longdouble(7.5))*t*d**(-1.75)
        lp=x*(6-7/d);lpp=x*x*(-6-7/d+14/d**2)
        Lp=-5*x*L/d;Lpp=L*x**2*(35/d**2-5/d)
    elif m=='hayward':
        d=1+2*q*q*x**3;mass=1/d;L=6*q*q*x**6/d**2
        root=np.sqrt(np.longdouble(18))*x*d**(-1.5)
        lp=x*(7-9/d);lpp=x*x*(-7-18/d+27/d**2)
        Lp=-6*x*L/d;Lpp=L*x**2*(54/d**2-12/d)
    else:
        d=1+q*x;mass=d**(-3);L=3*q*x**4/d**4
        root=np.sqrt(6/q)*d**(-2.5)
        lp=x*(5-5/d);lpp=x*x*(-5+5/d**2)
        Lp=-4*x*L/d;Lpp=20*x**2*L/d**2
    F=root**2;f=1-2*x*mass;fp=2*x*x*mass-2*L/x
    a=6*mass*x-2*L/x**2;A=a+4;b=4+4*F*q*q*x*x
    ap=2*L/x-6*mass*x*x-2*Lp/x**2
    app=12*mass*x**3-4*L-2*Lp/x-2*Lpp/x**2
    k=1-lp/(2*x)
    v12=-4*root*q*x**3
    if p=='axial':
        v11=6*x*x-6*mass*x**3+2*L
        v22=6*x*x-fp*lp/2+f*(-lpp/2+lp**2/4)+4*q*q*F*x**4
    else:
        v11=x*x*((24-8*f+a*(a-4*mass*x))/A+8*f*b/A**2)
        v12*=((5-f+2*L/x**2+2*f*k)/A+2*f*b/A**2)
        v22=6*k*x*x+fp*lp/2+f*(lpp/2+lp**2/4)+4*F*q*q*x**4*((5-f+2*L/x**2+4*f*k)/A+2*f*b/A**2)
    # Operator on (Psi,Phi,r Psi',r Phi'). Multiply by t^2 before FFT.
    zero=x*0
    if p=='polar':
        # K=P Psi + E Phi - f Psi'
        E=4*q*f*root*x**2/A; Ep=E*(fp/f+lp/2-2*x-ap/A)
        P=4*q*q*f*F*x**3/A-f*ap/A-3*x
        Pp=4*q*q*f*F*x**3/A*(fp/f+lp-3*x-ap/A)-(fp*ap+f*app)/A+f*(ap/A)**2+3*x*x
        op=[f*(ap/2+(Pp-v11)/x-2*q*q*F*x**3),f*((Ep-v12)/x-2*q*root*x**2),f*(A*x/2+P),f*E]
    else:op=[f/2,zero,f/2,zero]
    def series(a):
        v=fft(np.asarray(a),axis=-1).real[...,:40]/n/(np.longdouble(rho)**np.arange(40))
        v[abs(v)<1.e-13]=0
        return np.array(v,float)
    return series([f*f,f*fp,f*v11,f*v12,f*v22]),series(x*np.asarray(op))
def branch(C,e,op,w,p):
    # Finite part after separating log(r/2). The explicit frequency term
    # in -fH0 is +omega^2 r Psi.
    out=np.zeros((2,4))
    for a,(c,s) in enumerate(zip(C.real,e)):
        if abs(s-round(s))>1e-7:continue
        j=np.arange(c.shape[2]);L=-np.log(2)/2
        y=np.einsum('knjc,j->knc',c,L**j)
        dy=np.einsum('knjc,j->knc',c,j*L**(j-1))
        for k in range(len(y)):
            ex=int(round(s))-4*k+np.arange(y.shape[1])
            v=np.column_stack((y[k],-.5*(dy[k]+ex[:,None]*y[k])))
            for i,power in enumerate([-4,6] if p=='polar' else [-6,4]):
                idx=power-ex+2;sel=(idx>=0)&(idx<op.shape[1])
                out[i,a]+=w**(2*k)*np.sum(v[sel]*op[:,idx[sel]].T)
                if p=='polar':out[i,a]+=w**(2*k+2)*y[k,idx==0,0].sum()
    return out
