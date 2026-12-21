import numpy as np
import pandas as pd
from poles import write
def split(g,z):
    Y=g.wr.to_numpy()-1j*g.damping.to_numpy()
    distances=abs(Y[:,None]-z)
    for j in range(2):
        idx=np.where(distances.argmin(axis=1)==j)[0]
        if len(idx):
            i=idx[np.argmin(distances[idx,j])]
            if distances[i,j]<.08:yield j,g.iloc[i].to_dict()
def analyze():
    a=pd.read_csv('data/pencils.csv')
    peaks=pd.read_csv('data/peaks.csv')
    s=pd.read_csv('data/poles.csv')
    old=pd.read_csv('original_peaks.csv')
    smooth=[];raw=[];comparison=[]
    keys=['model','parity','u']
    for (m,p,u),group in a.groupby(keys):
        key=dict(model=m,parity=p,u=u)
        ref=group.query("channel=='joint' and rank==4").groupby(['dx','start'])
        assert (ref.size()==2).all()
        z=np.median(np.array([g.sort_values('wr').wr.to_numpy()-1j*g.sort_values('wr').damping.to_numpy() for _,g in ref]).view(float).reshape(-1,4),axis=0).view(complex)
        fits=[]
        for _,g in group.groupby(['dx','start','channel','rank']):
            for j,v in split(g,z):fits.append(dict(branch=j,**v))
        raw.extend(fits);g=pd.DataFrame(fits)
        if u>=.6:
            orig=old.query("geometry==@m.replace('_','--').title() and parity==@p and regularization_ratio==@u").iloc[0].peak_omega_M
            loc=peaks.query('model==@m and parity==@p and u==@u')
            pk=loc.query('R==1800').peak.item()
            prev=loc.query('R==900').peak.item()
            entry=dict(**key,original=orig,refined=pk,R_shift=abs(prev-pk))
        for j in range(2):
            sub=g.query("channel=='joint' and branch==@j")
            singles=g.query("channel!='joint' and branch==@j and rank<=6")
            fd=s.query('model==@m and parity==@p and u==@u and branch==@j')
            main=fd.query('N==70').iloc[0]
            row=dict(**key,branch=j,wr=main.wr,damping=main.damping,grav=main.grav,
                     fd_spread=np.hypot(fd.wr-main.wr,fd.damping-main.damping).max(),
                     n_joint=len(sub),n_individual=len(singles),single_wr=singles.wr.median(),single_damp=singles.damping.median())
            for k in ['wr','damping','grav','s2_s1','residual']:
                row['td_'+k]=sub[k].median()
                row['min_'+k]=sub[k].min();row['max_'+k]=sub[k].max()
            smooth.append(row)
            if u>=.6:
                label=['G','E'][j]
                for k in ['wr','damping','grav']:entry[label+'_'+k]=row[k]
                entry[label+'_old_delta']=abs(orig-main.wr)/main.damping
                entry[label+'_delta']=abs(pk-main.wr)/main.damping
                spread=np.abs(sub.wr.to_numpy()[:,None]-[pk,prev])/sub.damping.to_numpy()[:,None]
                entry[label+'_td_min']=spread.min();entry[label+'_td_max']=spread.max()
        if u>=.6:
            for post in ['_old_delta','_delta']:
                mode=min('GE',key=lambda l:entry[l+post])
                entry['mode'+post]=mode
                entry['min'+post]=entry[mode+post]
            comparison.append(entry)
    write('mode_summary',smooth);write('detuning',comparison);write('assigned_fits',raw)
    g=pd.DataFrame(smooth).query('u>=.6')
    print(g.n_joint.min(),g.n_individual.min(),g.fd_spread.max(),g.td_s2_s1.max(),g.max_s2_s1.max())
    for field in ['wr','damping','grav']:
        print(field,abs(g[field]-g['td_'+field]).max(),abs(g[field]-g['min_'+field]).max(),abs(g[field]-g['max_'+field]).max())
    print(pd.DataFrame(comparison)[keys+['refined','mode_delta','min_delta','min_old_delta']].round(5))
if __name__=='__main__':analyze()
