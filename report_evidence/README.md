# Report evidence for Ouro-1.4B

Run `python report_evidence/check.py` from the repository root with NumPy, pandas and Matplotlib installed. No GPU or model weights are needed. Generated tables, plots and figure statistics appear in `report_evidence/outputs/`. The four v5 report PDFs are in `figures/`. Figure 1 is the protocol diagram. The replots of Figures 2 through 4 use the measured data and differ in layout from the final PDFs.

| Report item | Recorded measurements |
|---|---|
| Table 1 | latent.csv, loop 8, native and 0.3. The clean profiles use 50 GSM8K and 48 synthetic prompts. |
| Figure 2 and Table 2 | B.csv, six matched injection sites. Final-token downstream gain is undefined. |
| Figure 3 | distributed.csv, Run B base arm, loops 4–8. Average seeds and replays within question. |
| Figure 4 | attention.csv, attention TV vs previous loop and loop 4, alpha 1, 0.3 and 0.1. |
| Table 3A | A.csv, distributed gain after restoring Q, K, V or attention probabilities (map). |
| Table 3B | B.csv, downstream gain for middle vs mid_map, paired by question. |

A and B are selected columns from the recorded per_question.csv files of runs 865555b37207 and cc86490f403b. The distributed trace comes from B trajectories.csv. Both runs use the same 30 GSM8K questions and 48 synthetic prompts. Count each question once. These extracts retain the 1% perturbation condition used in the report. Clean curves are selected from the supporting run's latent_curves.csv and attention_curves.csv. The clean and perturbation cohorts differ. The label semantic denotes synthetic two-hop.

The original Colab plotting routines for Figures 2 and 3 have been adapted to read local CSVs. Confidence intervals use 3,000 resamples of questions, preserving paired conditions. Table 3B uses seed 42 separately for each task and reports the difference of means with percentile bounds. Relative reductions divide by the corresponding control mean. For damping alone, compare middle-token controls across policies. The root experiment scripts also cover exploratory conditions outside the paper.

## Section 3 controls
controls.csv contains additional Run B question-level loop-8 measurements. The distributed arms are base (Gaussian), negative (sign reversed) and update (aligned with the preceding update) at 1% and 2%. The deterministic update arm uses one direction. The six matched localized sites and middle-site map restoration are also included at 2%. The 1% base rows overlap distributed.csv after averaging. Do not count them again. The main results use 1%.
