from series import coefficients,branch
from poles import write,models,parities
from vacuum import pol,ax
from pathlib import Path
import numpy as np
import pandas as pd
def analyze(file):
    if file.parent.name=="cache" and not file.stem.endswith("_0.9"):return
    d=np.load(file)
    m,p,u=file.stem.replace('_check','').rsplit('_',2)
    w=d['ws'];q=d['q'];K=int(d['order'])
    sign=-1 if p=='polar' else 1
    _,op=coefficients(m,p,q)
    vac=float(pol if p=='polar' else ax)
    bt=np.array([branch(d['c'],d['e'],op,z,p) for z in w])
    for tag in (['fit','exact'] if 'exact' in d else ['original']):
        exact=tag=='exact'
        T=d['exact' if exact else 'transform']
        A=d['exactamps' if exact else 'amps'][:,:,:2]
        B=bt@T;V=np.zeros((*A.shape[:2],4),complex)
        V[:,:,0]=1;V[:,:,2:]=A
        S,D=np.einsum('wib,wrb->iwr',B,V)
        H=D/S
        if exact:assert np.allclose([B[0,0,0],B[0,1,2],B[0,1,3],B[0,0,2],B[0,0,3]], [sign,sign,0,0,0],atol=1e-10), (file,B[0])
        for start in [10,9]:
            sel=np.where(d['r']%2==start%2)[0]
            if len(sel)<4:continue
            r=d['r'][sel]
            X=np.stack([r**0,(r/16)**(2*K+2),1/r**2],axis=1)
            weights=np.linalg.pinv(X)[0]
            def diff(x):return sign*((x-x[0])[:,sel]@weights)
            can=diff(A[:,:,0]);full=diff(H)
            for j,z in enumerate(w[1:],1):
                yield dict(model=m,parity=p,u=float(u),w=z,normalization=tag,start=start,N=int(d['N']),power=2*K,check='_check' in file.stem,
                     delta=can[j].real,kappa=can[j].real/z**2,vac_limit=vac,excess_over_limit=can[j].real/z**2-vac,
                     nu=can[j].imag/z,full_nu=full[j].imag/z,nu_gap=(full[j]-can[j]).imag/z,
                     full_delta=full[j].real,S_real=(S[j,sel]@weights).real,D_real=(D[j,sel]@weights).real,
                     D_imag=(D[j,sel]@weights).imag,cg_imag=(A[j,sel,0]@weights).imag,
                     S0=B[0,0,0].real,Dg0=B[0,1,2].real,De0=B[0,1,3].real)
def collect():
    rows=[a for folder in ['fast','cache'] for f in sorted(Path(folder).glob('*.npz')) for a in analyze(f)]
    data=pd.DataFrame(rows)
    data.to_csv('data/matching.csv',index=False)
    df=data.query("normalization=='fit' and start==10 and not check").copy()
    vac=df.query('u==0').set_index(['parity','w']).kappa
    df['excess_matched']=[r.kappa-vac[r.parity,r.w] for r in df.itertuples()]
    df.to_csv('data/response.csv',index=False)
    out=[]
    for keys,g in data.groupby(['model','parity','u','normalization','start','check']):
        if not {0.001,0.002,0.004}.issubset(set(g.w)):continue
        t=g.set_index('w')
        def limit(col,w=.001):return (4*t.loc[w,col]-t.loc[2*w,col])/3
        out.append(dict(zip(['model','parity','u','normalization','start','check'],keys))|dict(
           nu0=limit('nu'),full0=limit('full_nu'),nu0_gap=limit('nu_gap'),pair_change=limit('nu',.002)-limit('nu'),
           smaller_pair_change=limit('nu',.0005)-limit('nu') if .0005 in t.index else np.nan))
    pd.DataFrame(out).to_csv('data/dissipation.csv',index=False)
    print(data.query('u in [0,0.9] and start==10 and w==.002')[['model','parity','u','normalization','check','kappa','nu','full_nu','full_delta','S_real','D_real']].to_string(index=False))
if __name__=='__main__':collect()
