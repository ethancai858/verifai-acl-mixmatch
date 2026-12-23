# TROC (Trust-Region Off-Policy Consolidation)

This directory holds all TROC (`TROC-V` and `TROC-Q`) and VerifAI assets for LLM RLVR and cyber-autonomous control.

## Directory layout

| Folder | Contents |
|---|---|
| `scripts/` | Self-contained runnable Python scripts for LLM RLVR (`TROC-V`), continuous Scenic control (`TROC-Q`), VerifAI integration studies, and figure generation |
| `scenic/` | Scenic specifications for Robosuite MuJoCo Lift (`robosuite_lift_var.scenic`, `robosuite_lift_verifai.scenic` using Ethan's Scenic Robosuite PR) and MetaDrive Safe Highway (`metadrive_safe_highway.scenic`) |
| `results/` | Raw per-seed CSV logs for every benchmark, ablation, holdout, and VerifAI study |
| `figures/` | High-DPI PNG figures generated directly from `results/` by `scripts/make_paper_figures.py` |

## Documentation

- Full handoff guide for continuing this research with another agent: [../docs/TROC_HANDOFF.md](../docs/TROC_HANDOFF.md)
- Complete mathematical specification, 2017 to 2026 literature novelty audit, and diagrammed results: [../docs/troc_method_novelty_and_results.md](../docs/troc_method_novelty_and_results.md)
- Discrete `ACL27` control benchmarks and volatile PLR research log: [../docs/library_log.md](../docs/library_log.md)

## Quick reproduction commands

From the repository root (`ACL27`):

```bash
# 1. Regenerate all figures from logged CSVs
.venv-torch/bin/python troc/scripts/make_paper_figures.py

# 2. LLM RLVR Countdown (8 fresh holdout seeds)
.venv-torch/bin/python troc/scripts/llm_r1zero_countdown.py \
  --arms uniform_grpo dapo_grpo free_re_grpo free_re_dapo unconstrained_rft_dapo \
  --seeds 402 403 404 405 406 407 408 409 --groups 1600 --workers 4 \
  --out troc/results/repro_countdown.csv

# 3. LLM RLVR GraphPlan (zero hyperparameter retuning)
.venv-torch/bin/python troc/scripts/llm_r1zero_graphplan.py \
  --arms uniform_grpo dapo_grpo free_re_dapo \
  --seeds 501 502 503 504 505 506 --groups 1600 --workers 4 \
  --out troc/results/repro_graphplan.csv

# 4. VerifAI x TROC-V on LLM RLVR Countdown (+ post-training VerifAI-CE falsification audit)
.venv-torch/bin/python troc/scripts/verifai_llm_rlvr.py \
  --seeds 402 403 404 405 --groups 1600 --workers 5 \
  --out troc/results/results_verifai_llm_rlvr_4seed.csv

# 5. Scenic + VerifAI x TROC on ACL27 CartPole (+ live VerifAI-CE falsification audit)
.venv-torch/bin/python troc/scripts/verifai_scenic_control.py \
  --seeds 101 102 103 104 105 106 --steps 204800 --workers 5 \
  --out troc/results/results_verifai_scenic_cartpole_6seed.csv

# 6. Continuous Robosuite MuJoCo Scenic Lift (uses Ethan's Scenic PR venv)
/Users/ethancai/Projects/Ongoing/Scenic/.venv/bin/python troc/scripts/eval_free_twinq_robosuite.py \
  --arms DR free_twinq_ppo_v3 --seeds 201 202 203 204 --steps 250000 --workers 4 \
  --out troc/results/repro_robosuite.csv

# 7. Scenic + VerifAI x TROC-Q on Robosuite MuJoCo Lift (Ethan's Scenic PR + VerifaiRange)
/Users/ethancai/Projects/Ongoing/Scenic/.venv/bin/python troc/scripts/verifai_scenic_robosuite.py \
  --arms troc_q_uniform troc_q_verifai_halton troc_q_verifai_mix_ce \
  --seeds 301 302 303 304 --steps 250000 --workers 4 \
  --out troc/results/results_robosuite_verifai_250k.csv
```
