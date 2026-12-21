import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D as Line
from matplotlib.ticker import MultipleLocator
import pandas as pd
import numpy as np
from vacuum import ax,pol
from low import models,parities
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','font.size':9.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#697788','text.color':'#192d43','axes.labelcolor':'#192d43','xtick.color':'#35485c','ytick.color':'#35485c','legend.frameon':False})
names=['Bardeen','Hayward','Fan–Wang'];colors=['#19598f','#bd4f16','#058274']
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig('figures/'+name+'.'+ext,dpi=300,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
def decorate(a):
    a.grid(color='#ced7e0',linewidth=.53,alpha=.7);a.set_axisbelow(True)
    a.set_xlim(-.008,1.01);a.xaxis.set_major_locator(MultipleLocator(.2))
    a.set_xlabel(r'$u=\ell_X/\ell_{\rm ext}$',fontsize=12)
def panels(d,field,ylabels,values,file):
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.25))
    fig.subplots_adjust(wspace=.32,bottom=.2,top=.86)
    for i,(p,a,v) in enumerate(zip(parities,axes,values)):
        decorate(a)
        a.set_title(['(a)  Polar','(b)  Axial'][i],loc='left',fontsize=10.5,fontweight='bold')
        a.set_ylabel(ylabels[i],fontsize=12)
        a.axhline(v,ls=(0,(4,3)),lw=1.1,c='#505760')
        if file=='Scaled_response':a.axhline(0,c='#8e99a6',lw=.8)
        for m,col,s in zip(models,colors,['o','s','^']):
            for j,w in enumerate([.002,.004] if file=='Scaled_response' else [0.]):
                g=d[(d.parity==p)&((d.model==m)|(d.u==0))&(d.w==w)].sort_values('u')
                if j==0:a.plot(g.u,g[field],lw=1.6,color=col,marker=None if w else s,ms=3.1)
                else:a.plot(g.u,g[field],ls='none',marker=s,ms=4.0,mew=1.05,mfc='white',mec=col)
        a.margins(y=.09)
    handles=[Line([],[],color=c,marker=s,mfc='white',ms=4.5,label=t) for t,c,s in zip(names,colors,['o','s','^'])]
    handles.append(Line([],[],c='#505760',ls='--',label='Schwarzschild'))
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.08),columnspacing=1.7)
    if file=='Scaled_response':
        fig.text(.5,-.027,r'Lines  $M\omega=0.002$      •      Open symbols  $M\omega=0.004$',ha='center')
    save(fig,file)
def maxima():
    d=pd.read_csv('data/scattering.csv');poles=pd.read_csv('data/detuning.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.15),sharey=True)
    fig.subplots_adjust(wspace=.12,top=.85)
    for i,(a,u) in enumerate(zip(axes,[.9,.97])):
        g=d.query("model=='fan_wang' and parity=='axial' and u==@u and R==450").sort_values('w')
        r=poles.query("model=='fan_wang' and parity=='axial' and u==@u").iloc[0]
        a.axvspan(.8,1.4,color='#eef1f6')
        a.plot(g.w,g.mag,c='#182e43',lw=1.6)
        for l,c in zip(['G','E'],colors):
            a.axvline(r[l+'_wr'],ls='--',lw=1.2,c=c)
        a.set(title=rf'$u={u:.2f}$',xlabel=r'$M\omega$',xlim=(.3,1.32),ylim=(0,2.99))
        a.grid(axis='y',alpha=.27)
    axes[0].set_ylabel(r'$|\mathcal{R}_{gg}|$',fontsize=12)
    fig.legend(handles=[Line([],[],color=c,ls='--',label=t) for c,t in zip(colors,['Gravitationally led','Electromagnetically led'])]+[mpl.patches.Patch(color='#e5e9ef',label='Extended scan')],ncol=3,loc='upper center',bbox_to_anchor=(.5,1.08))
    save(fig,'Fan_Wang_axial_peaks')
if __name__=='__main__':
    panels(pd.read_csv('data/response.csv'),'kappa',[r'$\kappa_{2,+}$',r'$\kappa_{2,-}$'],[float(pol),float(ax)],'Scaled_response')
    maxima()
    g=pd.read_csv('data/impedance_grid.csv').query('start==10 and eps==1e-7').copy()
    assert len(g)==74
    g['w']=0.
    panels(g,'nu0',[r'$\nu_{2,+}^{(0)}$',r'$\nu_{2,-}^{(0)}$'],[-32/15,-16/5],'Dissipative_response')
