"""Question is the resampling unit. Keep tasks, scales and protocols separate."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def questions(df, cols, measures):
    prefix = df.groupby(['dataset', 'id', 'job'] + cols, as_index=False)[measures].mean()
    return prefix.groupby(['dataset', 'id'] + cols, as_index=False)[measures].mean()


def pool(df, cols, measures):
    return questions(df, cols, measures).groupby(['dataset'] + cols, as_index=False)[measures].mean()


def continuous_pair(a, b, metric, **labels):
    if metric not in a or metric not in b:
        return None
    x = a.assign(_value=pd.to_numeric(a[metric], errors='coerce')).groupby('id')['_value'].mean().rename('a')
    y = b.assign(_value=pd.to_numeric(b[metric], errors='coerce')).groupby('id')['_value'].mean().rename('b')
    m = pd.concat([x, y], axis=1, join='inner').dropna()
    m = m[np.isfinite(m.a) & np.isfinite(m.b)]
    if not len(m):
        return None
    delta = (m.b - m.a).to_numpy()
    rng = np.random.default_rng(42)
    boot = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(1)
    return dict(
        labels,
        metric=metric,
        n=len(delta),
        baseline_mean=float(m.a.mean()),
        treatment_mean=float(m.b.mean()),
        delta=float(delta.mean()),
        ci_low=float(np.quantile(boot, 0.025)),
        ci_high=float(np.quantile(boot, 0.975)),
    )


def paired_row(a, b, metric, baseline, treatment, family):
    a = a.set_index('id')[metric].astype(int)
    b = b.set_index('id')[metric].astype(int)
    ids = a.index.intersection(b.index)
    if not len(ids):
        return None
    u = a.loc[ids].to_numpy()
    v = b.loc[ids].to_numpy()
    diff = v - u
    fixes, breaks = (int((diff == 1).sum()), int((diff == -1).sum()))
    draws = np.random.default_rng(42).integers(0, len(diff), (10000, len(diff)))
    interval = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
    return dict(
        family=family,
        metric=metric,
        baseline=baseline,
        treatment=treatment,
        n=len(ids),
        baseline_correct=int(u.sum()),
        treatment_correct=int(v.sum()),
        baseline_accuracy=float(u.mean()),
        treatment_accuracy=float(v.mean()),
        delta=float(diff.mean()),
        fixes=fixes,
        breaks=breaks,
        both_correct=int(((u == 1) & (v == 1)).sum()),
        both_wrong=int(((u == 0) & (v == 0)).sum()),
        ci_low=float(interval[0]),
        ci_high=float(interval[1]),
        mcnemar_p=float(binomtest(fixes, fixes + breaks, 0.5).pvalue) if fixes + breaks else 1.0,
    )


def holm_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))),
    )
    adjusted = np.empty_like(values)
    adjusted[order] = sorted_adjusted
    return adjusted
