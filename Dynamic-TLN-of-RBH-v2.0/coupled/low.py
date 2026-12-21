"""Regenerate both complex amplitudes with the supplied matching algorithms."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0,'base')
import einstein_nled_master as master
models=['bardeen','hayward','fan_wang']
parities=['polar','axial']
grid=[.9,.99,.1,.2,.3,.4,.5,.6,.7,.8,.95]
def run(name,p,x,extra=False):
    b=name=='bardeen'
    polar=p=='polar'
    path=Path('cache')/f'{name}_{p}_{x:g}{"_check" if extra else ""}.npz'
    if path.exists():return
    q=x*master.extremal_charge(name,1.)
    order=2 if polar else 3
    N=18 if polar else (26 if name=='fan_wang' else 22)
    if extra: N+=4;order+=1
    if polar and b:import bardeen_polar_nearzone_dynamic_tln as s
    elif polar:import rbh_polar_metric_solver as s
    elif b:import bardeen_axial_metric_solver as s
    else:import rbh_axial_metric_solver as s
    model=master.build_model(name,q)
    if polar and b:
        modes,T=s.build_static_modes(model,N,order,5+int(extra))
        transform=np.diag(1/T);fn=s.response_coefficient
    else:
        modes=s.build_modes(*([q] if b else [name,q]),N,order,(5 if b or polar else 6)+int(extra))
        T=s.physical_transform(model,modes)[:2]
        transform=np.zeros((4,4),complex);transform[:2,:2],transform[2:,2:]=T
        fn=s.response_coeff
    tol=2e-12 if polar else 2.3e-14
    ctl=dict(horizon_offset=2e-6,rtol=tol,atol=.01*tol)
    rs=[10.,12.,14.,16.]
    if x in [.9,.99] and not extra: rs+=[9.,11.,13.,15.]
    ws=[0.,.001,.002,.004] if x!=.9 else [0.,.0005,.001,.002,.004]
    amps=np.array([[fn(model,modes,T,w,r,ctl)[:3] for r in rs] for w in ws])
    np.savez(path,ws=ws,r=rs,c=[a[1] for a in modes],e=[a[0] for a in modes],q=q,transform=transform,amps=amps,order=order,N=N)
    print(path,flush=True)
if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    for p in parities:
        for m in models:
            if sys.argv[1:] and (m+'_'+p) not in sys.argv[1:]:continue
            run(m,p,.9)
