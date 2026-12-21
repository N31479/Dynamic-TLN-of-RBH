"""Check the reported ranges against the numerical products."""
from pathlib import Path
import pandas as pd
import numpy as np
from vacuum import pol,ax
def read(name):return pd.read_csv('data/'+name+'.csv')
def main():
    a=read('impedance_grid').query('start==10 and eps==1e-7')
    assert len(a)==74 and not a.duplicated(['model','parity','u']).any()
    assert abs(a.nu0-a.current_nu).max()<2e-10
    assert np.allclose(a.query('u==0').sort_values('parity').kappa0,[float(ax),float(pol)],atol=1e-6,rtol=0)
    for _,g in a.groupby(['model','parity']):
        assert (np.diff(g.sort_values('u').nu0)>0).all()
    finite=read('response')
    assert len(finite)==296 and (finite.query("parity=='axial'").power==6).all()
    assert (finite.query("parity=='polar'").power==6).all()
    assert (finite.N==34).all() and (finite.normalization=='exact').all()
    baseline=finite.query('u==.9 and w==.002')
    assert (baseline.excess_matched>0).sum()==5
    z=read('matching').query("u==.9 and w==.002 and start==10 and not check")
    spread=z.pivot(index=['model','parity'],columns='normalization',values='kappa')
    assert spread.original.notna().all() and abs(spread.fit-spread.original).max()<.006
    d=read('dissipation').query("normalization=='exact' and start==10 and not check")
    assert abs(d.nu0_gap).max()<1e-8
    f=read('poles');assert len(f)==720 and (f.groupby(['model','parity','u','N']).size()==2).all()
    t=read('mode_summary').query('u>=.6')
    assert len(t)==36 and t.n_joint.min()==27
    assert abs(t.wr-t.td_wr).max()<.002 and abs(t.damping-t.td_damping).max()<.002
    assert ((t.grav>.5)==(t.branch==0)).all()
    x=read('detuning')
    assert len(x)==18 and x.min_old_delta.max()<.875 and x.min_delta.max()<.86
    assert (x.mode_delta!=x.mode_old_delta).sum()==2
    assert read('solver_comparison').finer_relative.max()<1e-6
    for path in ['Scaled_response','Dissipative_response','Fan_Wang_axial_peaks']:
        assert Path('figures/'+path+'.pdf').is_file()
    print('Checked 74 background and parity combinations, 36 target modes and 18 maxima.')
if __name__=='__main__':main()

def check_revision():
    t=pd.read_csv('../tables/Table_07_qnm_proximity.csv')
    assert len(t)==18
    g=abs(t.peak_omega_M-t.omega_g_R_M)/t.damping_g_M
    e=abs(t.peak_omega_M-t.omega_e_R_M)/t.damping_e_M
    assert np.allclose(np.minimum(g,e),t.damping_width_offset,rtol=0,atol=1.e-10)
    assert ((g<e)==(t['mode']=='g')).all()
    ids=set(t[t.crosses_one][['geometry','parity','regularization_ratio']].itertuples(index=False,name=None))
    assert ids=={('Bardeen','polar',.6),('Hayward','polar',.6),('Hayward','polar',.9),
                 ('Hayward','polar',.97),('Hayward','axial',.9),('Fan--Wang','axial',.6)}
    c=read('coefficients').query('u==.9')
    err=(4*c['kappa_0.002']-c['kappa_0.004'])/3-c.kappa0
    pol=abs(err[c.parity=='polar']).max()
    ax=abs(err[c.parity=='axial']).max()
    print('Maximum absolute intercept differences, polar and axial:',pol,ax)
    assert pol<5e-6 and ax<5e-6
    o=read('polar_convergence').query('N==34 and power==6')
    assert len(o)==3 and np.isclose(abs(o.error).max(),pol,atol=1.e-10)
    h=read('hayward_reconstruction').query('start==10 and w>=.002')
    ref=c.query("model=='hayward' and parity=='polar'").iloc[0]
    for r in h.itertuples():
        assert abs(r.delta_can_real-r.w**2*ref['kappa_'+str(r.w)])<3.e-9
        assert r.delta_full_real<0<r.delta_can_real
        assert abs(r.D_real-r.Dgs_real-r.cgDgr_real-r.ceDer_real)<1.e-10
    a=read('competing_axial_peaks').query("model=='fan_wang'")
    for (u,R),v in a.groupby(['u','R']):
        low,high=v.sort_values('peak').height
        assert high>low
        if R==1800:
            assert np.allclose([low,high],{.9:[1.6525,1.6681],.97:[2.0048,2.7088]}[u],rtol=0,atol=.0001)
    print('Checked the polar reconstruction, the two peak heights and the six detuning crossings.')
if __name__=='__main__':check_revision()
