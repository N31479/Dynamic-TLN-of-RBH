"""Schwarzschild response, logarithmic recurrence and conserved-current benchmark."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'metric_level/bardeen_axial/codes'))
import bardeen_axial_metric_solver as s
from bardeen_axial_nearzone_basis import build_modes
OUT=ROOT/'results/response_checks';OUT.mkdir(parents=True,exist_ok=True)

def run():
    model=s.build_model(0.);modes=build_modes(0.,22,2,6);Ts,Tr,Ps,Pr=s.physical_transform(model,modes);ctrl=dict(horizon_offset=2e-6,rtol=2e-13,atol=2e-15)
    radii=[10.,12.,14.,16.];freqs=[.0005,.001,.002,.004]
    static=[s.response_coeff(model,modes,(Ts,Tr),0,r,ctrl)[0] for r in radii]
    def ext(v):return s.extrapolate(radii,v,.001,2)[0]
    rows=[]
    for om in freqs:
        vals=[s.response_coeff(model,modes,(Ts,Tr),om,r,ctrl)[0] for r in radii]
        # -4 converts metric-normalized axial response to unit-leading RW master response.
        delta=-4*ext(np.array(vals)-np.array(static));currents=[];horizon_flux=[]
        for r in radii:
            hv,hd=s.horizon_basis(model,om,r,**ctrl);av,ad=s.basis_data(modes,(Ts,Tr),r,om)
            B=np.vstack([av,ad]);H=np.vstack([hv,hd]);col=np.linalg.norm(B,axis=0);C=np.linalg.solve(B/col,H)/col[:,None];weights=np.linalg.solve(C[:2,:],np.array([1,0],complex));v=hv@weights;d=hd@weights
            current=np.imag(np.vdot(v,float(model.f(r))*d));currents.append(current)
            rh=2.;eps=ctrl['horizon_offset'];Vh=s.master.potential_matrix(model,'axial',rh,2);first=Vh/(.5-2j*om);u0=(np.eye(2)+eps*first)@weights;du0=-1j*om*u0/float(model.f(rh+eps))+first@weights
            horizon_flux.append(np.imag(np.vdot(u0,float(model.f(rh+eps))*du0)))
        rows.append(dict(omega_M=om,master_delta_real=delta.real,master_delta_imag=delta.imag,real_over_omega2=delta.real/om**2,imag_over_omega=delta.imag/om,flux_relative_error=float(max(abs(np.array(currents)/np.array(horizon_flux)-1)))))
    # Source r^{-2} log(r/2) term at O(omega^2), directly from recurrence.
    e,c=modes[0];n=int(round(4-(e-4)));raw_log=-.5*c[1,n,1,0]
    result=dict(rows=rows,log_coefficient=float(raw_log.real),analytic_dissipative_coefficient=64/5,analytic_log_coefficient=128/5,master_static_response_real=float((-4*ext(static)).real))
    regular=[]
    for ratio in [.1,.03,.01]:
        rr,_=s.solve_ratio(ratio,[.001],controls=ctrl)
        regular.append(dict(ratio=ratio,real_over_omega2=-4*rr[0]['raw_delta_real']/1e-6,imag_over_omega=-4*rr[0]['raw_delta_imag']/.001))
    result['regularization_limit']=regular
    result['analytic_conservative_coefficient']=4384/75-128/5*np.log(2.)
    (OUT/'schwarzschild_benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
