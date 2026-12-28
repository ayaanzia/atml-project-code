"""Plot newly computed tables; panel layouts correspond to the available paper outline.

Usage: python -m analysis.figures --rq1-dir outputs/analysis/rq1
    --rq2-dir outputs/analysis/rq2 --supporting-dir outputs/analysis/supporting
    --actual-prefix-dir outputs/analysis/actual-prefix --output-dir outputs/figures
No final manuscript layout or measured values are embedded in this module.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS = {1.0: '#18657b', 0.3: '#bc532b'}
LABELS = {1.0: 'Ordinary', 0.3: 'Damped (alpha=0.3)'}


def finish(fig, root, name):
    fig.tight_layout()
    fig.savefig(root / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def paired_figures(root, output):
    curves = pd.read_csv(root / 'curves.csv')
    for dataset, g in curves[curves.eps == 0.01].groupby('dataset'):
        sites = g[(g.loop == 8) & g.arm.isin(['middle', 'final'])]
        if len(sites):
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for alpha in (1.0, 0.3):
                v = sites[sites.alpha == alpha].set_index('arm').reindex(['middle', 'final'])
                ax.plot([0, 1], v.gain, 'o-', color=COLORS[alpha], label=LABELS[alpha])
            ax.set_xticks([0, 1], ['Middle token', 'Final token'])
            ax.axhline(1, color='gray', ls=':')
            ax.set(ylabel='Loop-8 whole-sequence gain', title=dataset)
            ax.legend()
            finish(fig, output, f'figure2_sites_{dataset}')
        base = g[g.arm == 'base']
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for alpha in (1.0, 0.3):
            v = base[base.alpha == alpha].sort_values('loop')
            axes[0].plot(
                [4] + v.loop.tolist(),
                [1] + v.gain.tolist(),
                'o-',
                color=COLORS[alpha],
                label=LABELS[alpha],
            )
            axes[1].plot(
                [4] + v.loop.tolist(),
                [1] + v.initial_cos.tolist(),
                'o-',
                color=COLORS[alpha],
            )
        axes[0].axhline(1, color='gray', ls=':')
        axes[0].set(ylabel='Distributed gain', xlabel='Loop', title=dataset)
        axes[1].set(ylabel='Cosine with realized H4 kick', xlabel='Loop')
        axes[0].legend()
        finish(fig, output, f'figure3_direction_{dataset}')
        mlp = g[(g.loop == 8) & g.arm.str.startswith('mlp')].copy()
        if len(mlp):
            mlp['fraction'] = mlp.arm.str[3:].astype(int) / 100
            base8 = base[base.loop == 8].assign(fraction=0.0)
            mlp = pd.concat([base8, mlp])
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for alpha in (1.0, 0.3):
                v = mlp[mlp.alpha == alpha].sort_values('fraction')
                ax.plot(v.fraction, v.gain, 'o-', color=COLORS[alpha], label=LABELS[alpha])
            ax.set(
                yscale='log',
                xlabel='MLP response fraction removed',
                ylabel='Loop-8 gain',
                title=dataset,
            )
            ax.legend()
            finish(fig, output, f'figure5_mlp_{dataset}')


def notebook_overviews(root,output):
    """Original A/B overview panels, using the same saved statistics."""
    curves=pd.read_csv(root/'curves.csv')
    ly=pd.read_csv(root/'layer_means.csv')
    raw=pd.read_csv(root/'trajectories.csv')
    part='A' if curves.arm.isin(['Q','K','V','map','mlp100']).any() else 'B'
    sizes=sorted(curves.eps.unique())
    completed=len(raw[['job','seed']].drop_duplicates())
    planned=108*3
    for ds in curves.dataset.unique():
        df=curves[(curves.dataset==ds)&(curves.eps==sizes[0])]
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
        fig.suptitle(f'Ouro  /  {part}  /  {ds}  •  {sizes[0]:.1%} kick  •  {completed}/{planned} shards')
        def bar(ax,metric,title):
            v=df[df.loop==8].pivot(index='arm',columns='alpha',values=metric).dropna(how='all')
            v.rename(columns={1.:'Native',.3:'Damped'}).plot.barh(ax=ax,color=['#BC532B','#18657B'])
            ax.set(title=title,ylabel='')
        bar(axes[0,0],'gain','Loop 8 gain (log axis)' if part=='A' else 'Loop 8 gain')
        if part=='A':axes[0,0].set_xscale('log')
        axes[0,0].axvline(1,color='gray',ls=':')
        for a,label,color in [(1.,'Native','#18657B'),(.3,'Damped','#BC532B')]:
            v=df[(df.arm=='base')&(df.alpha==a)].sort_values('loop')
            axes[0,1].plot([4]+list(v.loop),[1]+list(v.gain),'-o',label=label,color=color)
            axes[1,1].plot(v.loop,v.rms_relative_ratio,'-o',label=label,color=color)
        for ax,title in [
            (axes[0,1],'Distributed perturbation gain'),
            (axes[1,1],'Final RMSNorm • relative distance after / before'),
        ]:
            ax.axhline(1,ls=':',color='gray');ax.legend();ax.set(title=title,xlabel='Loop')
        if part=='A':
            h=ly[(ly.dataset==ds)&(ly.arm=='base')&(ly.eps==sizes[0])&(ly.alpha==1)].pivot(index='loop',columns='layer',values='growth')
            v=max(abs(h.to_numpy()).max(),1e-6)
            ax=axes[1,0];im=ax.imshow(h,cmap='RdBu_r',aspect='auto',vmin=-v,vmax=v)
            ax.set_yticks(range(4),range(5,9));ax.set_xticks(range(0,24,3),range(1,25,3))
            ax.set(
                title='Native within-layer change in gain',
                xlabel='Layer',
                ylabel='Loop',
            );fig.colorbar(im,ax=ax)
        else:bar(axes[1,0],'downstream_gain','Loop 8 gain strictly downstream of the source')
        finish(fig,output,'overview_'+part+'_'+ds)


def supporting_figures(root, output):
    path = root / 'latent_curves.csv'
    if path.exists():
        frame=pd.read_csv(path)
        for dataset,group in frame.groupby('dataset'):
            fig,axes=plt.subplots(1,3,figsize=(11,3))
            for alpha in (1.,.3):
                values=group[(group.alpha==alpha)&(group.loop>=4)].sort_values('loop')
                for ax,metric in zip(
                    axes,
                    ('fluctuation_mean','raw_cosine_mean','distance_d4_mean'),
                ):
                    ax.plot(values.loop,values[metric],'o-',color=COLORS[alpha],label=LABELS[alpha])
                    ax.set(xlabel='Loop',ylabel=metric.removesuffix('_mean'))
            axes[0].legend()
            fig.suptitle(dataset)
            finish(fig,output,'latent_geometry_'+dataset)
    path = root / 'attention_curves.csv'
    if path.exists():
        frame = pd.read_csv(path)
        for dataset, g in frame.groupby('dataset'):
            fig, axes = plt.subplots(1, 2, figsize=(8, 3))
            for alpha in (1.0, 0.3):
                v = g[(g.alpha == alpha) & (g.loop >= 4)].sort_values('loop')
                for ax, metric in zip(axes, ['tv_previous_mean', 'tv_d4_mean']):
                    ax.plot(v.loop, v[metric], 'o-', label=LABELS[alpha], color=COLORS[alpha])
                    ax.set(xlabel='Loop', ylabel=metric.removesuffix('_mean'))
            axes[0].legend()
            fig.suptitle(dataset)
            finish(fig, output, f'figure4_attention_{dataset}')
    path = root / 'available_case_summary.csv'
    if path.exists():
        frame=pd.read_csv(path)
        fig,axes=plt.subplots(1,2,figsize=(8,3))
        native=frame[frame.condition.str.startswith('native')].sort_values('depth')
        axes[0].plot(native.depth,100*native.accuracy,'o-')
        axes[0].set(xlabel='Native recurrent depth',ylabel='Robust accuracy (%)')
        late=frame[frame.depth==8].sort_values('alpha')
        axes[1].plot(late.alpha,100*late.accuracy,'o-')
        baseline=frame[frame.condition=='native_d4'].accuracy
        if len(baseline):axes[1].axhline(
            100*baseline.iloc[0],
            color='gray',
            ls=':',
            label='Native depth 4',
        )
        axes[1].set(xlabel='Accepted update fraction at depth 8',ylabel='Robust accuracy (%)')
        finish(fig,output,'supporting_generation')
    path = root / 'signed_projection_raw.csv'
    if path.exists():
        frame=pd.read_csv(path)
        selected=frame[(frame.scale==.005)&(frame.direction=='error_plus')]
        for dataset,group in selected.groupby('dataset'):
            fig,axes=plt.subplots(1,2,figsize=(8,3))
            for alpha in (1.,.3):
                means=group[group.alpha==alpha].groupby('loop')[['signed_gain','margin_effect']].mean()
                for ax,metric,reference in zip(axes,['signed_gain','margin_effect'],[1,0]):
                    ax.plot(means.index,means[metric],'o-',label=LABELS[alpha],color=COLORS[alpha])
                    ax.axhline(reference,color='gray',ls=':')
                    ax.set(xlabel='Loop',ylabel=metric)
            axes[0].legend()
            finish(fig,output,'supporting_signed_projection_'+dataset)
    path = root / 'signed_gain_per_question.csv'
    if path.exists():
        frame = pd.read_csv(path)
        selected = frame[frame.replay_match.astype(bool) & (frame.direction == 'branch') & (frame.scale == 0.005)]
        points = selected.groupby(['id', 'group', 'alpha'])[['norm_gain', 'signed_gain']].mean().reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ax, metric in zip(axes, ['norm_gain', 'signed_gain']):
            for alpha in (1.0, 0.3):
                v = points[points.alpha == alpha]
                ax.scatter(np.full(len(v), alpha), v[metric], alpha=0.5, color=COLORS[alpha])
            ax.axhline(1, color='gray', ls=':')
            ax.set(xticks=[0.3, 1.0], xticklabels=['Damped', 'Ordinary'], ylabel=metric)
        finish(fig, output, 'figure6_actual_prefix')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rq1', 'rq2', 'supporting', 'actual-prefix'):
        parser.add_argument(f'--{name}-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for root in (args.rq1_dir, args.rq2_dir):
        if root:
            paired_figures(root, args.output_dir)
            notebook_overviews(root, args.output_dir)
    for root in (args.supporting_dir, args.actual_prefix_dir):
        if root:
            supporting_figures(root, args.output_dir)
if __name__ == '__main__':
    main()
