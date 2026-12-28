"""Run from any folder with Python, pandas, numpy and matplotlib."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure2 import make_plot
from figure3 import render
root=Path(__file__).resolve().parent
out=root/'outputs'
out.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(root/(name+'.csv'))
a,b=read('A'),read('B')
key=['dataset','alpha']
for df in (a,b):
    assert not df.duplicated(key+['id','arm']).any()
    for (ds,alpha,arm),g in df.groupby(key+['arm']):
        assert len(g)=={'gsm8k':30,'semantic':48}[ds]
read('latent').query('loop==8 and alpha!=0.1').to_csv(out/'table1.csv',index=False)
b[b.arm.isin(['first','middle','final'])].groupby(key+['arm'])[['site_distance_gain','downstream_gain']].mean().to_csv(out/'table2.csv')
a.pivot_table(index=key,columns='arm',values='gain')[['base','Q','K','V','map']].to_csv(out/'table3A.csv')
v=b.pivot(index=key+['id'],columns='arm',values='downstream_gain')
rows=[]
for ds,n,expected in [('gsm8k',30,[76.5,56.5,16.6]),('semantic',48,[52.7,21.8,15.0])]:
    d=v.loc[ds]
    means=d.groupby('alpha').middle.mean()
    pct=[100*(1-means[.3]/means[1.])]
    idx=np.random.default_rng(42).integers(n,size=(3000,n))
    for alpha in [1.,.3]:
        g=d.loc[alpha].sort_index()
        diff=(g.middle-g.mid_map).to_numpy()
        lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
        pct.append(100*diff.mean()/g.middle.mean())
        rows.append([ds,alpha,g.middle.mean(),g.mid_map.mean(),diff.mean(),lo,hi,pct[-1]])
    print(ds,'damping, native restoration, damped restoration (%)',np.round(pct,3))
    np.testing.assert_allclose(pct,expected,atol=.051)
pd.DataFrame(rows,columns='dataset alpha control clean_P reduction low high percent'.split()).to_csv(out/'table3B.csv',index=False)
make_plot(out)
render(out)
plt.rcdefaults()
fig,ax=plt.subplots(2,2,figsize=(7,4),sharex=True,layout='constrained')
for j,(ds,title) in enumerate([('gsm8k','GSM8K'),('semantic','Synthetic two-hop')]):
    ax[0,j].set_title(title)
    for i,(metric,label) in enumerate([('tv_previous_mean','TV vs previous loop'),('tv_d4_mean','TV vs loop 4')]):
        for a,marker in zip([1,.3,.1],'os^'):
            x=read('attention').query('dataset==@ds and loop>=5 and alpha==@a').sort_values('loop')
            ax[i,j].plot(x.loop,x[metric],marker=marker,label=f'α = {a}')
        ax[i,j].set_xticks([5,6,7,8])
        if not j: ax[i,j].set_ylabel(label)
        if i: ax[i,j].set_xlabel('Loop')
ax[0,0].legend(fontsize=7)
fig.savefig(out/'figure4_replot.pdf')

controls=read('controls')
assert not controls.duplicated(['dataset','id','eps','alpha','arm']).any()
controls.groupby(['dataset','eps','arm','alpha'])[['gain','initial_cos','site_distance_gain','downstream_gain']].mean().to_csv(out/'controls_summary.csv')
