"""Extract response-power metric coefficients from the canonical Hayward basis."""
from pathlib import Path
import sys,json
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'metric_level/hayward_fanwang_polar/codes'))
import rbh_polar_metric_solver as s
from rbh_polar_nearzone_basis import build_modes
from rbh_polar_asymptotic import eval_components
import einstein_nled_master as master
OUT=ROOT/'results/response_checks';OUT.mkdir(parents=True,exist_ok=True)

def metric_op(x,q,w2):
    r=1/x;D=r**3+2*q*q;m=r**3/D;mp1=6*q*q*r*r/D**2;mpp=12*q*q*r/D**2-36*q*q*r**4/D**3
    L=6*q*q/D**2;Lp=-36*q*q*r*r/D**3;Lpp=-72*q*q*r/D**3+324*q*q*r**4/D**4
    LF=18*r**7/D**3;LFp=LF*(7/r-9*r*r/D)
    f=1-2*m/r;fp=-2*mp1/r+2*m/r**2
    a=6*m/r-2*r*r*L;ap=6*mp1/r-6*m/r**2-4*r*L-2*r*r*Lp
    app=6*mpp/r-12*mp1/r**2+12*m/r**3-4*L-8*r*Lp-2*r*r*Lpp
    A=a+4;den=r*A;denp=A+r*ap
    _,_,v11,v12,v22=eval_components('hayward',x,q)
    ops=[]
    for col in range(4):
        psi,phi,psip,phip=[mp.mpf(int(i==col)) for i in range(4)]
        psipp=-(fp/f)*psip-((w2-f*v11)*psi-f*v12*phi)/f**2
        z=A*psi/2;zp=ap*psi/2+A*psip/2;zpp=app*psi/2+ap*psip+A*psipp/2
        sqrtLF=3*mp.sqrt(2)*x/(1+2*q*q*x**3)**mp.mpf('1.5')
        varphi=phi/(2*sqrtLF)+q*psi/(2*r)
        varphip=phip/(2*sqrtLF)-phi*LFp/(4*LF*sqrtLF)+q*(psip/r-psi/r**2)/2
        num=8*q*f*LF*varphi/r-2*r*f*zp-6*z
        nump=8*q*((fp*LF+f*LFp)*varphi/r+f*LF*varphip/r-f*LF*varphi/r**2)-2*((f+r*fp)*zp+r*f*zpp)-6*zp
        kp=(nump*den-num*denp)/den**2
        H=-zp-r*kp+4*LF*q*varphi/r**2
        ops.append(-f*H)
    return ops

def operators(q,rho='.035',N=128):
    mp.mp.dps=65;rho=mp.mpf(rho);out=np.zeros((2,17,4),complex)
    sums=[[[mp.mpc(0) for col in range(4)] for n in range(17)] for w in range(2)]
    for i in range(N):
        theta=2*mp.pi*i/N;x=rho*mp.exp(1j*theta);a=metric_op(x,q,0);b=metric_op(x,q,1)
        for w,ops in enumerate([a,[b[j]-a[j] for j in range(4)]]):
            for n in range(17):
                fac=x*mp.exp(-1j*n*theta)
                for col in range(4):sums[w][n][col]+=ops[col]*fac
    for w in range(2):
        for n in range(17):
            for col in range(4):out[w,n,col]=complex(sums[w][n][col]/(N*rho**n))
    out[abs(out)<1e-35]=0
    return out

def branch_coeff(modes,ops,omega,power):
    ans=[];logt=-np.log(2.)/2
    for exponent,c in modes:
        z=0j
        for k in range(c.shape[0]):
            for n in range(c.shape[1]):
                e=exponent-4*k+n
                for w in range(2):
                    for idx in range(17):
                        p=idx-1
                        for j in range(c.shape[2]):
                            if abs(e+2*p-power)<1e-7:
                                z+=omega**(2*(k+w))*logt**j*np.dot(ops[w,idx,:2],c[k,n,j])
                            if abs(e+2+2*p-power)<1e-7:
                                z+=omega**(2*(k+w))*(-.5)*(e*logt**j*np.dot(ops[w,idx,2:],c[k,n,j])+(j*logt**(j-1)*np.dot(ops[w,idx,2:],c[k,n,j]) if j else 0))
        ans.append(z)
    return np.array(ans)

def run():
    ratio=.9;q=ratio*master.extremal_charge('hayward',1.);model=master.build_model('hayward',q,1.)
    modes=build_modes('hayward',q,18,2,5);Ts,Tr,Ps,Pr=s.physical_transform(model,modes);T=np.zeros((4,4),complex);T[:2,:2]=Ts;T[2:,2:]=Tr
    ops=operators(mp.sqrt(mp.mpf(12)/25))
    data=json.loads((OUT/'hayward_polar.json').read_text());radii=[10.,12.,14.,16.];ctrl=dict(horizon_offset=2e-6,rtol=2e-12,atol=2e-14)
    static=[s.response_coeff(model,modes,(Ts,Tr),0,r,ctrl) for r in radii]
    # Use the same extrapolation map at every frequency, including zero.
    def extrap(vals):return s.extrapolate(radii,vals,.001,2)[0]
    cg0=extrap([a[0] for a in static]);ce0=extrap([a[1] for a in static]);kst=s.direct_static_fit(model)
    result=[]
    for om in [0.,.0005,.001,.002,.004]:
        if om==0:cg,ce=cg0,ce0
        else:
            a=[s.response_coeff(model,modes,(Ts,Tr),om,r,ctrl) for r in radii];cg=extrap([v[0] for v in a]);ce=extrap([v[1] for v in a])
        lead=branch_coeff(modes,ops,om,-4)@T;tail=branch_coeff(modes,ops,om,6)@T
        amps=np.array([1,0,cg,ce]);S=lead@amps;D=tail@amps
        row=dict(omega_M=om,cg_real=cg.real,cg_imag=cg.imag,ce_real=ce.real,source_coefficient_real=S.real,source_coefficient_imag=S.imag,local_tail_real=tail[0].real,response_g_tail_real=(tail[2]*cg).real,response_e_tail_real=(tail[3]*ce).real,total_response_real=D.real,total_response_imag=D.imag,metric_ratio_real=(D/S).real,metric_ratio_imag=(D/S).imag,canonical_k_real=kst-(cg-cg0).real,canonical_k_imag=-(cg-cg0).imag)
        result.append(row)
    for row in result:
        row['full_metric_k_real']=kst-(row['metric_ratio_real']-result[0]['metric_ratio_real']);row['full_metric_k_imag']=-(row['metric_ratio_imag']-result[0]['metric_ratio_imag'])
    (OUT/'prescription_comparison.json').write_text(json.dumps(dict(geometry='Hayward polar',ratio=ratio,k_static=kst,cg0_real=cg0.real,rows=result),indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
