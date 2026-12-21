import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
base=here/'data'
fits=json.loads((base/'all_models_static_fits.json').read_text())
data=pd.read_csv(base/'all_models_static_direct.csv')
models={'bardeen':('Bardeen',4/(3*np.sqrt(3))), 'hayward':('Hayward',4/(3*np.sqrt(3))), 'fan_wang':('Fan–Wang',8/27)}
plt.rcParams.update({'pdf.fonttype':42,'font.size':10})
fig,axs=plt.subplots(2,3,figsize=(9.45,5.15),sharex=True,layout='constrained')
for i,parity in enumerate(['polar','axial']):
    for j,(model,(label,ext)) in enumerate(models.items()):
        d=data.query('model==@model and parity==@parity')
        f=fits[f'{model}_{parity}']
        u=np.linspace(0,.99,300)
        coeff=lambda key,powers:sum(c*(u*ext)**p for c,p in zip(f[key],f[powers]))
        a=axs[i,j]
        a.axhline(0,color='.6',lw=.65)
        a.plot(u,coeff('coviello_coefficients','coviello_powers'),color='#be561e',ls='--',lw=1.45,label='Coviello et al. [17]')
        g=coeff('fit_coefficients','fit_powers')
        a.plot(u,g,color='#19598f',lw=1.6,label='Fit to the direct calculation')
        a.scatter(d.ell_over_ell_ext,d.k2_static_direct,color='#19598f',edgecolors='white',lw=.4,s=16,zorder=4,label='Direct calculation')
        a.grid(alpha=.18)
        a.set_title(label+' '+parity)
        if j==0:a.set_ylabel(r'$k_2^{\rm static}$')
        if i==1:a.set_xlabel(r'$\ell_X/\ell_{\rm ext}$')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.savefig(here/'figures/all_models_static_direct.pdf')
