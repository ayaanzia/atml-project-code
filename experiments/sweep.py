"""Portable atomic A/B checkpoints; one complete prefix/seed per directory."""
import time
import shutil
import hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
from data.replay import design
from experiments.paired import measure, SCOLS, LCOLS
from utils.io import sha, write_json, read_json, ensure_manifest, save_table


def compute_shard(m, j, seed, config):
    started = time.monotonic()
    rows = []
    layers = []
    tokens = {}
    sig = {}
    for eps in config.sizes:
        for arm in config.branches(seed):
            for alpha in config.alphas:
                a, b, t, h, site, _ = measure(m, j, seed, eps, alpha, arm, config)
                family = ('middle' if arm == 'mid_map' else arm) if site >= 0 or arm in ('negative', 'update') else 'base'
                assert sig.setdefault((eps, family), h) == h, 'Mismatched input perturbations'
                meta = dict(
                    **design(j),
                    seed=seed,
                    eps=eps,
                    arm=arm,
                    alpha=alpha,
                    site=site,
                    kick_hash=h,
                )
                for i, row in enumerate(a):
                    rows.append(dict(**meta, loop=i + 4, **dict(zip(SCOLS, row))))
                if b is not None:
                    for i, row in enumerate(b):
                        layers.append(dict(
                            seed=seed,
                            eps=eps,
                            arm=arm,
                            alpha=alpha,
                            loop=5 + i // 24,
                            layer=i % 24 + 1,
                            **dict(zip(LCOLS, row)),
                            initial=a[0, 0],
                        ))
                if t is not None:
                    tokens[f'{arm}_eps{eps}_alpha{alpha}'] = t
    df = pd.DataFrame(rows)
    df['initial'] = df.groupby(['eps', 'arm', 'alpha']).distance.transform('first')
    for col in [
        'distance',
        'site_distance',
        'upstream',
        'downstream',
        'proposal',
        'predicted',
        'final_distance',
    ]:
        df['gain' if col == 'distance' else col + '_gain'] = df[col] / df.initial
    df['pre_relative'] = df.pre_distance / df.pre_clean_norm
    df['post_relative'] = df.proposal / df.post_clean_norm
    df['nll_cost'] = df.kick_nll - df.clean_nll
    df['nll_drift'] = df.clean_nll - df.groupby(['eps', 'arm', 'alpha']).clean_nll.transform('first')
    df['step_gain'] = df.distance / df.incoming.replace(0, np.nan)
    df['raw_step_gain'] = df.proposal / df.incoming.replace(0, np.nan)
    df['rms_absolute_ratio'] = df.proposal / df.pre_distance.replace(0, np.nan)
    df['rms_relative_ratio'] = df.post_relative / df.pre_relative.replace(0, np.nan)
    df['rms_angle_ratio'] = df.post_angle / df.pre_angle.replace(0, np.nan)
    df.loc[
        df.site < 0,
        [
            'site_distance',
            'upstream',
            'downstream',
            'site_distance_gain',
            'upstream_gain',
            'downstream_gain',
        ],
    ] = np.nan
    assert len(df) == len(config.branches(seed)) * len(config.sizes) * len(config.alphas) * 5 and np.allclose(df.query('loop==4').gain, 1)
    return (
        df,
        pd.DataFrame(layers),
        tokens,
        dict(seconds=time.monotonic() - started, **design(j), seed=seed),
    )


def source_hash():
    """Hash only retained source, configurations and immutable inputs."""
    root = Path(__file__).resolve().parents[1]
    files = [root / 'run_experiments.py']
    for directory in ('configs','data','models','utils','experiments','analysis'):
        files.extend(p for p in (root/directory).rglob('*')
                     if p.is_file() and p.suffix in ('.py','.json','.yaml','.txt'))
    checksum = hashlib.sha256()
    for path in sorted(files):
        checksum.update(str(path.relative_to(root)).encode())
        checksum.update(path.read_bytes())
    return checksum.hexdigest()


def complete(path, key, job, seed):
    if not (path / 'meta.json').exists():
        return False
    meta = read_json(path / 'meta.json')
    assert meta['key'] == key and meta['job'] == design(job) and (meta['seed'] == seed)
    for name, expected in meta['files'].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == expected, path / name
    return True


def run(model, jobs, config, root, model_config, runtime):
    from models.interventions import attention_interventions
    from experiments.preflight import preflight
    scientific = dict(
        protocol='paired_AB',
        probe=asdict(config),
        model=asdict(model_config),
        jobs=[design(j) for j in jobs],
        source=source_hash(),
    )
    scientific['model'].pop('device')
    scientific['numerics'] = {k: runtime[k] for k in ('torch', 'versions', 'model_implementation_sha256')}
    root = ensure_manifest(root, scientific)
    write_json(root / 'runtime.json', runtime)
    key = sha(scientific)
    shards = root / 'shards'
    shards.mkdir(exist_ok=True)
    with attention_interventions(model):
        preflight(model, jobs[0], config)
        for seed in config.seeds:
            for job in jobs:
                path = shards / f"{job['job_id']}__s{seed}"
                if complete(path, key, job, seed):
                    continue
                temporary = path.with_name(path.name + '.partial')
                if temporary.exists():
                    shutil.rmtree(temporary)
                temporary.mkdir()
                states, layers, tokens, meta = compute_shard(model, job, seed, config)
                save_table(states, temporary / 'states.csv')
                save_table(layers, temporary / 'layers.csv')
                if tokens:
                    np.savez(temporary / 'tokens.npz', **tokens)
                files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in temporary.iterdir()}
                write_json(
                    temporary / 'meta.json',
                    dict(
                        meta,
                        key=key,
                        job=design(job),
                        files=files,
                        arms=config.branches(seed),
                        runtime=runtime,
                    ),
                )
                assert complete(temporary, key, job, seed)
                temporary.replace(path)
                print(f"{config.part}: {job['job_id']} seed={seed} complete", flush=True)
