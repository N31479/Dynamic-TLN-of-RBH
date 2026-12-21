"""Merge independently regenerated canonical responses using exact normalization."""
import pandas as pd
def main():
    p=pd.read_csv('data/polar_orders.csv')
    a=pd.read_csv('data/axial_orders.csv')
    select='start==10 and N==34 and power==6 and normalization=="exact"'
    d=pd.concat([p.query(select),a.query(select)],ignore_index=True)
    assert len(d)==296 and not d.duplicated(['model','parity','u','w']).any()
    v=d.query('u==0').set_index(['parity','w']).kappa
    d['excess_matched']=[t.kappa-v[t.parity,t.w] for t in d.itertuples()]
    d.to_csv('data/response.csv',index=False)
    ref=pd.read_csv('data/impedance_grid.csv').query('u==.9 and start==10 and eps==1e-7')[['model','parity','kappa0']]
    polar=p.query('u==.9 and start==10 and w>=.002').pivot(index=['model','parity','N','power'],columns='w',values='kappa').reset_index()
    polar['intercept']=(4*polar[.002]-polar[.004])/3
    polar=polar.merge(ref,on=['model','parity'])
    polar['error']=polar.intercept-polar.kappa0
    polar.to_csv('data/polar_convergence.csv',index=False)
    pair=a.query('u==.9 and start==10 and w>=.002').pivot(index=['model','parity','N','power','normalization'],columns='w',values='kappa').reset_index()
    pair['intercept']=(4*pair[.002]-pair[.004])/3
    pair['ratio']=4*pair[.004]/pair[.002]
    pair=pair.merge(ref,on=['model','parity'])
    pair['error']=pair.intercept-pair.kappa0
    pair.to_csv('data/axial_convergence.csv',index=False)
    print(pair.query('normalization=="exact"').to_string(index=False))
if __name__=='__main__':main()
