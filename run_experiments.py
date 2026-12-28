"""Where Disturbances Spread in a Looped Language Model.

Run from this directory. RQ1 reproduces notebook B; RQ2 reproduces notebook A.
Clean geometry/attention, directional controls and generated-divergence tests
are separate retained supporting studies. Full runs require pretrained model
weights, pinned Transformers custom code and a CUDA device with sufficient RAM.
No generation or weights are needed for --help or --dry-run.
"""
import argparse
import sys
import subprocess
from pathlib import Path
EXPERIMENTS = (
    'rq1',
    'rq2',
    'all',
    'propagation',
    'attention_interventions',
    'mlp_interventions',
    'profiles',
    'latent_geometry',
    'attention_routing',
    'supporting',
    'directional_probes',
    'rival_attention',
    'generation',
    'actual-prefix',
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--experiment', choices=EXPERIMENTS, default='all')
    parser.add_argument(
        '--model',
        default='ByteDance/Ouro-1.4B',
        help='Model identifier or compatible local checkpoint; weights are never bundled',
    )
    parser.add_argument(
        '--revision',
        default='574fa66cb8bf5abdc979642d01cf2b79b16bfab1',
        help='Pinned checkpoint and remote-code revision',
    )
    parser.add_argument('--device', default='cuda:0', help='Device for one frozen FP16 replica')
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='First of three A/B direction seeds (default 42,43,44); supporting-study seeds remain fixed',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('outputs'),
        help='Runtime output root, created automatically',
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        help='Limit questions per task for small runs; full published cohorts are the default',
    )
    parser.add_argument(
        '--smoke',
        action='store_true',
        help='A/B: one semantic prefix, seed and size; supporting studies: small subsets of their frozen banks',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print selected protocols without downloading a model or writing outputs',
    )
    parser.add_argument(
        '--verify-data',
        action='store_true',
        help='Also retrieve public GSM8K and verify stored text, targets and selected IDs',
    )
    parser.add_argument(
        '--supporting-python',
        type=Path,
        help='For --experiment all: Python from a second environment with the recorded supporting-study dependencies',
    )
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        parser.error('--num-samples must be positive')
    return args


def selected_stages(experiment):
    if experiment == 'all':
        return [
            'rq1',
            'rq2',
            'profiles',
            'directional_probes',
            'rival_attention',
            'generation',
            'actual-prefix',
        ]
    if experiment == 'supporting':
        return ['profiles', 'directional_probes', 'rival_attention']
    return [{
        'propagation': 'rq1',
        'latent_geometry': 'profiles',
        'attention_routing': 'profiles',
    }.get(experiment, experiment)]


def main():
    args = parse_args()
    stages = selected_stages(args.experiment)
    if args.dry_run:
        print('Selected stages:', ', '.join(stages))
        print('Model:', args.model, 'revision:', args.revision, 'device:', args.device)
        print('A/B: 30 GSM8K questions x two fixed replays + 48 synthetic receivers; 8 loops; H4 injection.')
        print(
            'A/B directions:',
            [args.seed] if args.smoke else list(range(args.seed, args.seed + 3)),
            'sizes:',
            [0.01] if args.smoke else [0.01, 0.02],
        )
        print('Ordinary alpha=1 and damped alpha=0.3; smoke/limited runs do not reproduce full-cohort statistics.')
        print('Supporting profiles use a different synthetic bank and a 50-question GSM8K development cohort.')
        return
    if args.experiment == 'all':
        if args.supporting_python is None:
            raise SystemExit('The two recorded Torch versions require separate environments. Supply --supporting-python PATH for all, or run rq1/rq2 individually; see configs/*-constraints.txt.')
        script = Path(__file__).resolve()
        common = ['--model', args.model, '--revision', args.revision, '--device', args.device,
                  '--output-dir', str(args.output_dir), '--seed', str(args.seed)]
        if args.smoke:
            common.append('--smoke')
        if args.num_samples is not None:
            common += ['--num-samples', str(args.num_samples)]
        if args.verify_data:
            common.append('--verify-data')
        for python, experiment in [(sys.executable,'rq1'),(sys.executable,'rq2'),
                                   (str(args.supporting_python),'supporting'),
                                   (str(args.supporting_python),'generation'),
                                   (str(args.supporting_python),'actual-prefix')]:
            subprocess.run([python,str(script),'--experiment',experiment]+common,check=True)
        return
    import torch
    required_torch = '2.11.0' if stages[0] in ('rq1','rq2','attention_interventions','mlp_interventions') else '2.14.1'
    if str(torch.__version__).split('+')[0] != required_torch:
        raise SystemExit(f'This protocol was executed with torch=={required_torch}; found {torch.__version__}. Install the matching configs/*-constraints.txt.')
    from configs.model import ModelConfig
    from models.ouro import load_model, runtime_info
    from experiments.sweep import source_hash, run
    from data.replay import cohort
    from utils.io import ensure_manifest, write_json
    from utils.attention import attention_session
    config = ModelConfig(args.model, args.revision, args.device)
    if args.verify_data:
        from data.gsm8k import verify_public_dataset
        print('Verified GSM8K fingerprint:', verify_public_dataset())
    model, tokenizer = load_model(config)
    runtime = runtime_info(model)
    if args.verify_data:
        from data.synthetic import verify_receivers
        verify_receivers(tokenizer)
        print('Verified exact synthetic receiver reconstruction')
    seeds = (args.seed,) if args.smoke else tuple(range(args.seed, args.seed + 3))
    sizes = (0.01,) if args.smoke else (0.01, 0.02)
    count = args.num_samples or (2 if args.smoke else None)
    for stage in stages:
        if stage in ('rq1', 'rq2', 'attention_interventions', 'mlp_interventions'):
            if stage == 'rq1':
                from experiments.rq1.disturbance_propagation import configuration
                arms = None
            else:
                from experiments.rq2.attention_interventions import configuration
                arms = {
                    'attention_interventions': ('base', 'Q', 'K', 'V', 'map'),
                    'mlp_interventions': ('base', 'mlp10', 'mlp25', 'mlp50', 'mlp75', 'mlp100'),
                }.get(stage)
            probe_config = configuration(seeds, sizes, arms)
            jobs = cohort(tokenizer, 'smoke' if args.smoke else 'full', args.num_samples)
            run(model, jobs, probe_config, args.output_dir / stage, config, runtime)
            continue
        from data.profiles import profile_cases
        from data.gsm8k import development_bank
        root = ensure_manifest(
            args.output_dir / ('actual-prefix' if stage == 'actual-prefix' else 'supporting'),
            dict(
                protocol='actual_prefix_v1' if stage == 'actual-prefix' else 'damping_supporting_v1',
                model=args.model,
                revision=args.revision,
                num_samples=count,
                smoke=args.smoke,
                source=source_hash(),
                numerics={k:runtime[k] for k in ('torch','versions','model_implementation_sha256')},
            ),
        )
        write_json(root / 'runtime.json', runtime)
        if stage == 'actual-prefix':
            from experiments.supplementary.actual_prefix import run as run_actual
            run_actual(model, tokenizer, root, args.smoke, count)
            continue
        cases, probes, semantic, gain_ids = profile_cases(tokenizer, count)
        from experiments.supporting_preflight import quick_preflight
        from experiments.supporting import profile_stage, probe_stage, causal_stage
        with attention_session(model):
            write_json(
                root / 'preflight.json',
                quick_preflight(model, tokenizer, semantic[0], development_bank()[0]),
            )
            if stage == 'profiles':
                profile_stage(model, root, cases)
            elif stage == 'directional_probes':
                probe_stage(model, root, probes)
            elif stage == 'rival_attention':
                causal_stage(model, root, semantic, gain_ids)
            elif stage == 'generation':
                from experiments.supplementary.generation import run as run_generation
                run_generation(model, tokenizer, root, count, runtime)
        print(f'Completed {stage}', flush=True)
if __name__ == '__main__':
    main()
