from pathlib import Path
ROOT=Path(__file__).resolve().parent
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timezone

import io,hashlib,base64,zlib
def make_plot(folder):
    folder.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(ROOT/"B.csv")
    sites=['first','early','middle','evidence','random_site','final']
    labels=['First','Quarter','Middle','Evidence','Random','Final']
    rng=np.random.default_rng(42)
    plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'font.family':'DejaVu Serif'})
    fig,axes=plt.subplots(1,2,figsize=(6.65,2.95))
    fig.subplots_adjust(left=.105,right=.99,wspace=.36,top=.785,bottom=.16)
    rows=[]
    for ax,(task,n,title) in zip(axes,[('gsm8k',30,'(a) GSM8K'),('semantic',48,'(b) Synthetic two-hop')]):
        d=df[(df.dataset==task)&df.eps.eq(.01)&df.arm.isin(sites)&df.alpha.isin([1,.3])]
        wide=d.pivot(index='id',columns=['arm','alpha'],values='gain')
        x=wide.loc[:,[(s,a) for s in sites for a in [1.,.3]]].to_numpy().reshape(n,6,2)
        assert np.isfinite(x).all() and len(d)==n*12
        # Same resampled question IDs for every site and both policies within task.
        boot=x[rng.integers(0,n,(3000,n))].mean(axis=1)
        mu=x.mean(axis=0)
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,label in enumerate(labels):
            diff=boot[:,j,0]-boot[:,j,1]
            rows.append([task,label,n,*[v[j,i] for i in [0,1] for v in [mu,lo,hi]],mu[j,0]-mu[j,1],*np.quantile(diff,[.025,.975]),int((x[:,j,0]>x[:,j,1]).sum())])
        y=np.arange(6)
        for i,(name,col) in enumerate([('Native','#234B70'),(r'Damped ($\alpha=0.3$)','#BD6029')]):
            ax.barh(y+(i-.5)*.37,mu[:,i],height=.32,color=col,label=name,xerr=np.maximum(0,[mu[:,i]-lo[:,i],hi[:,i]-mu[:,i]]),error_kw=dict(ecolor='#222',elinewidth=.75,capsize=1.5,capthick=.7))
        ax.axvline(1,color='#222',linestyle=(0,(3,2)),linewidth=.85,label='Unit gain')
        ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set_xlim(0,hi.max()*1.08)
        ax.set_title(f'{title} ($n={n}$)',fontsize=9,pad=5)
        ax.set_xlabel('Whole-sequence gain at loop 8')
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=3)
        ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='upper center',ncol=3,frameon=False)
    out=pd.DataFrame(rows,columns='dataset site n native low_N high_N damped low_D high_D native_minus_damped low_diff high_diff lower_with_damping'.split())
    out.to_csv(folder/'Figure2_statistics.csv',index=False)
    for fmt in ['pdf','png']:
        fig.savefig(folder/('Figure2.'+fmt),dpi=400,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    
    print('Saved to',folder)

if __name__=="__main__":
    make_plot(ROOT/"outputs")
