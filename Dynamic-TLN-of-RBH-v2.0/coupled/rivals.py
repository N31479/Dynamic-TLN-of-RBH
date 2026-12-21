from realaxis import *
rows=[]
for m,u,locs in [('bardeen',.6,[.481,.579]),('fan_wang',.9,[.538,.833]),('fan_wang',.97,[.55,.874])]:
    for R in [300.,450.,900.,1800.,3600.]:
        for loc in locs:
            w=loc+np.arange(-20,21)*.0003
            y=abs(response(m,'axial',u,w,R,2.5e-6,.012))
            i=np.argmax(y);assert 0<i<len(y)-1
            a,b,c=y[i-1:i+2]
            rows.append(dict(model=m,u=u,R=R,peak=w[i]+.00015*(a-c)/(a+c-2*b),height=b))
            print(rows[-1],flush=True)
    write('competing_axial_peaks',rows)
