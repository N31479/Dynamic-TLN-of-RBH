"""Convergence of the zero-frequency coefficients, holding the exact leading powers fixed."""
from limits import *
def run():
    rows=[]
    for u in [0.,.9,.99]:
        for m in (models if u else ['bardeen']):
            for p in parities:
                q=u*master.extremal_charge(m,1.)
                T=np.diag([1/6,1,1,1]) if p=='polar' else np.diag([.5,1,-2.,1])
                for N in [26,30,34]:
                    c,e,_=basis(m,p,q,N,1,5,.56)
                    path=Path('higher')/f'{m}_{p}_{u:g}_check.npz'
                    np.savez(path,q=q,c=c,e=e,r=np.arange(9.,17.),order=2 if p=='polar' else 3,transform=T,exact=T)
                    for row in calc(path):
                        if row['normalization']=='exact':rows.append(dict(N=N,**row))
                print(m,p,u,rows[-1],flush=True)
                write('radial',rows)
if __name__=='__main__':
    Path('higher').mkdir(exist_ok=True)
    run()
