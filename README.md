# Latent Dynamics and Attention Routing in the Late Recurrent Loops of Looped LLMs

Experiments on disturbance propagation in the frozen ByteDance Ouro-1.4B model. RQ1 examines latent-state dynamics; RQ2 tests attention routing and MLP contributions. The main protocol injects disturbances after loop 4 and observes loops 5–8 under ordinary recurrence and damping (`alpha=0.3`), using fixed GSM8K replays and synthetic two-hop prompts.

## Directory structure

```text
configs/                    Model settings, experiment grids and dependency constraints
data/                       Dataset construction and prompt handling
  inputs/                   Immutable questions and replay tokens
models/                     Model loading, recurrence and intervention hooks
utils/                      Perturbations, metrics, attention, scoring and I/O
experiments/
  rq1/                      Disturbance propagation and direction controls
  rq2/                      Attention and MLP interventions
  supplementary/            Generation and actual-divergence studies
analysis/                   Aggregation, statistics, figures and tables
tests/                      Lightweight numerical and input checks
LICENSES/                   Third-party attribution
run_experiments.py          Experiment CLI
requirements.txt            Dependencies
```

## Commands

Run these commands from the directory containing `run_experiments.py`. Use Python 3.11 and a CUDA-capable GPU for model experiments. The pinned pretrained weights and custom model code download on first use.

Install the main experiment dependencies:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c configs/paired-constraints.txt
```

Run either research question, or check a small subset:

```bash
.venv/bin/python run_experiments.py --experiment rq1
.venv/bin/python run_experiments.py --experiment rq2
.venv/bin/python run_experiments.py --experiment rq1 --smoke --output-dir outputs/smoke
```

Full runs use the recorded cohorts, seeds and perturbation sizes. Results go to `outputs/`. Use `--device`, `--output-dir` or `--num-samples` to change execution settings; `--help` lists all options.

The supporting studies used a different PyTorch release and require a second environment:

```bash
python3.11 -m venv .venv-supporting
.venv-supporting/bin/python -m pip install -r requirements.txt -c configs/supporting-constraints.txt
```

Run all retained experiments, including the supporting studies:

```bash
.venv/bin/python run_experiments.py --experiment all \
  --supporting-python .venv-supporting/bin/python
```

Regenerate summaries, figures and tables after the corresponding experiments finish:

```bash
for rq in rq1 rq2; do
  .venv/bin/python -m analysis.aggregate \
    --input-dir outputs/$rq --output-dir outputs/analysis/$rq
done

for study in supporting actual-prefix; do
  .venv-supporting/bin/python -m analysis.supporting \
    --input-dir outputs/$study --output-dir outputs/analysis/$study
done

.venv/bin/python -m analysis.figures \
  --rq1-dir outputs/analysis/rq1 \
  --rq2-dir outputs/analysis/rq2 \
  --supporting-dir outputs/analysis/supporting \
  --actual-prefix-dir outputs/analysis/actual-prefix \
  --output-dir outputs/figures

for study in rq1 rq2 supporting actual-prefix; do
  .venv/bin/python -m analysis.tables \
    --input-dir outputs/analysis/$study --output-dir outputs/tables/$study
done
```
