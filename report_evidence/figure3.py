from pathlib import Path
ROOT=Path(__file__).resolve().parent

import io, base64, gzip
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
def render(out):
    out.mkdir(parents=True, exist_ok=True)
    d=pd.read_csv(ROOT/"distributed.csv")
    assert len(d)==3240 and not d.duplicated(['job','seed','alpha','loop']).any()
    metrics=['gain','initial_cos']
    q=d.groupby(['dataset','id','alpha','loop'])[metrics].mean()
    rng=np.random.default_rng(42)
    plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(6.7,4.25),sharex=True,sharey='row')
    loops=np.arange(4,9)
    rows=[]
    for j,(ds,title,n) in enumerate([('gsm8k','GSM8K',30),('semantic','Synthetic two-hop',48)]):
        axes[0,j].set_title(f'{title} ($n={n}$)',fontsize=10)
        draws=rng.integers(n,size=(3000,n))
        for i,k in enumerate(metrics):
            ax=axes[i,j]
            ax.set_xticks(loops)
            ax.grid(axis='y',color='.91',linewidth=.6)
            ax.axhline(1 if i==0 else 0,ls='--',lw=.8,color='.4')
            if i: ax.set_xlabel('Loop')
            for a,label,color,marker in [(1,'Native','#234B70','o'),(.3,r'Damped ($\alpha=0.3$)','#BD6029','s')]:
                x=q.loc[ds,k].xs(a,level='alpha').unstack('loop')[loops].sort_index().values
                assert x.shape==(n,5) and np.isfinite(x).all() and np.allclose(x[:,0],1)
                y=x.mean(0)
                lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5],axis=0)
                ax.fill_between(loops,lo,hi,color=color,alpha=.18,lw=0)
                ax.plot(loops,y,color=color,marker=marker,ms=4,lw=1.6,label=label)
                rows.extend((ds,k,a,t,n,b,l,h) for t,b,l,h in zip(loops,y,lo,hi))
    axes[0,0].set_ylabel('Perturbation gain')
    axes[1,0].set_ylabel('Cosine with loop 4')
    axes[1,0].set_ylim(-.055,1.06)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    pd.DataFrame(rows,columns=['dataset','metric','alpha','loop','n','mean','lower95','upper95']).to_csv(out/'Figure3_statistics.csv',index=False)
    for ext in ['png','pdf']:
        fig.savefig(out/f'Figure3.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
    print('Saved to',out)

if __name__=="__main__":
    render(ROOT/"outputs")
