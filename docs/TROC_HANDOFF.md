# TROC Research Handoff Guide (Agent Continuity Document)

Use this document to resume the **TROC (Trust-Region Off-Policy Consolidation)** research directly from another agent or session with zero lost context.

---

## 1. Repository state and environments

| Item | Path / Value |
|---|---|
| Repository | `/Users/ethancai/Projects/Ongoing/ACL27` (`origin`: `https://github.com/ethancai858/verifai-acl-mixmatch.git`, branch `main`) |
| TROC package | `troc/` (`scripts/`, `scenic/`, `results/`, `figures/`, `README.md`) + `docs/troc_method_novelty_and_results.md`, `docs/TROC_HANDOFF.md`, `docs/library_log.md` |
| Untouched code | `acl_bench/`, `atlas/`, `cluster/`, `run/`, `../Scenic`, `../SIPACL` |
| LLM RLVR + ACL27 + VerifAI venv | `/Users/ethancai/Projects/Ongoing/ACL27/.venv-torch/bin/python` (`torch`, `scenic`, `verifai`, `gymnasium`, `scipy`, `matplotlib`) |
| Robosuite + Scenic PR + VerifAI venv | `/Users/ethancai/Projects/Ongoing/Scenic/.venv/bin/python` (`scenic` editable from `../Scenic/src`, `robosuite`, `mujoco`, `verifai`; scripts append `ACL27/.venv/lib/python3.11/site-packages` for `torch`) |
| MetaDrive venv | Separate MetaDrive environment if re-running `eval_free_twinq_metadrive.py` |

---

## 2. Scenic and VerifAI usage map

| Benchmark | Scenic used? | VerifAI used? | Exact files |
|---|---|---|---|
| **ACL27 Discrete (FrozenLake, CartPole, Pendulum, Acrobot, LunarLander)** | **Yes** (`acl_bench/envs/*.scenic` with `VerifaiRange`) | **Yes** (frozen `verifai` exam suites + `troc/scripts/verifai_scenic_control.py` live training/falsification) | `acl_bench/envs/*.scenic`, `troc/scripts/verifai_scenic_control.py` |
| **Robosuite MuJoCo Lift (Ethan's Scenic PR)** | **Yes** (`model scenic.simulators.robosuite.model`, `RobosuiteSimulator`) | **Yes** (`robosuite_lift_verifai.scenic` + `verifai_scenic_robosuite.py`, full 250k 4-seed sweep completed) | `troc/scenic/robosuite_lift_var.scenic`, `troc/scenic/robosuite_lift_verifai.scenic`, `troc/scripts/eval_free_twinq_robosuite.py`, `troc/scripts/verifai_scenic_robosuite.py` |
| **MetaDrive Safe Highway (boundary condition)** | **Yes** (`metadrive_safe_highway.scenic`, `scenic.simulators.metadrive`) | No | `troc/scenic/metadrive_safe_highway.scenic`, `troc/scripts/eval_free_twinq_metadrive.py` |
| **LLM RLVR Countdown** | No (pure text/arithmetic prompts) | **Yes** in `verifai_llm_rlvr.py` (`FeatureSampler`: Halton, CE-fail, CE-ZPD, plus post-training CE falsification audit) | `troc/scripts/llm_r1zero_countdown.py`, `troc/scripts/verifai_llm_rlvr.py` |
| **LLM RLVR GraphPlan** | No (pure text graph shortest-path prompts) | No | `troc/scripts/llm_r1zero_graphplan.py` |

---

## 3. Summary of verified results (all at strictly matched rollout / step budgets)

Detailed math, pseudocode, 2017 to 2026 literature comparisons, and plotted figures are in [troc_method_novelty_and_results.md](troc_method_novelty_and_results.md).

1. **LLM RLVR Countdown (8 fresh holdout seeds `402-409`, 1,600 groups x 8 completions, 4-layer RoPE Causal Transformer):**
   - `free_re_grpo` (`TROC-V` on GRPO) vs `uniform_grpo`: **`0.4200` vs `0.3107`** (`+92.0%` more RLVR gain, 8/8 paired seeds, `p = 0.000002`; hard `k=3,4`: `+18.8%`, `p = 0.017`). At 50% budget (`0.3539`), beats 100% GRPO (`p = 0.0117`).
   - `free_re_dapo` (`TROC-V` on DAPO) vs `dapo_grpo`: **`0.4231` vs `0.3056`** (`+103.5%` more RLVR gain, 8/8 paired seeds, `p = 0.000017`; hard `k=3,4`: `+32.7%`, 8/8 seeds, `p = 0.0019`). At 50% budget (`0.3628`), beats 100% DAPO (`p = 0.000114`, 8/8 seeds) and 100% GRPO (`p = 0.0022`).
   - Ablations: `pre_dapo` curriculum alone = `0.3111` (`+0.1%`, `p = 0.97`). `focus_r1zero` (curriculum + TROC-V) = `0.4012` (trails uniform + TROC-V).
   - KL-guard ablation (`eval_rft_horizon_ablation.py`): at gentle `K_con = 6` (both 1,600 and 3,200 groups, 6 seeds), `TROC-V` (`0.4726` pass@1, `0.561` pass@8, `0.168` entropy) and `unconstrained_rft_dapo` (`0.4713`, `0.572`, `0.167`) are statistically indistinguishable (`p = 0.93`) because 6 steps stays inside the trust region. Under aggressive consolidation (`K_con = 30`, 4 seeds), unconstrained RFT overfits and cuts useful DAPO batches (`opt_steps`: `32.5 -> 25.3`), while `TROC-V`'s moving-snapshot KL guard auto-stops drift and wins 4/4 seeds (`0.3892` vs `0.3497` mean `pass@1`, `p = 0.0150`; `0.1588` vs `0.1350` hard `pass@1`, 4/4 seeds).
2. **LLM RLVR GraphPlan (6 fresh seeds `501-506`, zero hyperparameter changes):**
   - `free_re_dapo` vs `uniform_grpo`: **`0.1798` vs `0.1570`** (`+51.3%` more RLVR gain, 6/6 seeds, `p = 0.0498`); multi-hop hard `L=3,4`: **`0.0267` vs `0.0050`** (`+433%`, 5/6 seeds, `p = 0.0428` vs GRPO and `p = 0.0393` vs DAPO).
3. **Continuous Robosuite MuJoCo Scenic Lift (Ethan's Scenic PR, 8 paired seeds `101-104` + `201-204`, 250k steps):**
   - `free_twinq_ppo_v3` (`TROC-Q`) vs PPO `DR`: **Hard lift `0.6906` vs `0.0812`** (`+750.0%`, 8/8 seeds, `p = 0.000102`); **Random lift `0.7156` vs `0.3187`** (`+124.5%`, 7/8 seeds, `p = 0.0395`); **Hard return `+86.3` vs `+41.6`** (`+107.4%`, 8/8 seeds, `p = 0.000064`).
   - Fresh holdout (`201-204` alone): Hard lift `0.7063` vs `0.0750` (`+841.7%`, 4/4, `p = 0.0089`).
4. **Discrete Cyber-Autonomous RL (`ACL27`, `docs/library_log.md`):**
   - FrozenLake `+552.3%` vs PLR / `+299%` vs DR; CartPole `+72.2%` vs PLR / `+84.4%` vs DR; Pendulum `+153.2%` vs PLR; Acrobot `0/12` failures; LunarLander half-budget `+292.0%` vs PLR (8/8, `p = 0.00081`) / `+89.9%` vs DR (7/8, `p = 0.0065`).
5. **Documented boundary condition (MetaDrive Safe Highway, 100k steps):**
   - Uniform PPO `DR` (`0.500` hard / `0.913` random on seeds `101-104`) outperformed all curriculum arms, `free_critic_awr` (`0.425` hard), and plain `TROC-Q` (`0.313` hard) because abrupt `-10` crash vs `+15` goal cliffs break OOD Q-extrapolation.
   - Replacing OOD Q-maximization with 100% in-support **`TROC-Q-IQL-AWAC`** (`eval_conservative_metadrive.py`, Implicit Expectile-V `tau=0.70` + AWAC snapshot-KL) recovered **`+48.0%` hard success over plain `TROC-Q`** (`0.313 -> 0.463`, 3/4 seeds, `p = 0.0605`), closing most of the gap to `DR` (`0.500`, `p = 0.21`) and confirming the OOD crash-cliff root cause.

### 3.1 Frontier literature search (2025 to 2026 ideas combined with TROC-V)

Tested in `troc/scripts/explore_troc_v_frontier.py` (Countdown) and `troc/scripts/eval_her_graphplan.py` (GraphPlan) at strictly matched 1,600-group budgets:

| Idea / Arm | Literature Origin | Result vs `TROC-V` (`free_re_dapo`) | Verdict |
|---|---|---|---|
| `troc_v_her_add` (Additive hard-only `k>=3` Hindsight Goal Relabeling) | HER (Andrychowicz 2017) + RLVR all-0 recovery | Countdown 8 seeds: **`0.4399` vs `0.4231`** (`+118.2%` vs DAPO, **7/8 seeds**, `p = 0.22`; hard `0.1994` vs `0.1825`, 6/8) | **Best overall mean & hard on Countdown** |
| `troc_v_her_eapo_add` (Additive `k>=3` HER + Asymmetric EAPO Phase 1) | HER + EAPO (2026) | Countdown 8 seeds: `0.4371` mean (`k=4`: `0.091` vs `0.080`, 6/8) and **significant 50%-budget speedup** (`p50`: `0.3826` vs `0.3628`, 7/8, **`p = 0.0312`**) | **Best sample efficiency / mid-training speedup** |
| `her_troc_v` / `her_eapo_troc_v` (ungated `L>=2` HER on GraphPlan) | HER on shortest-path graphs | GraphPlan 6 seeds: `her_eapo_troc_v` boosted `L2` (`0.483` vs `0.445`, 5/6) but **hurt** `hard L3-4` (`0.017` vs `0.029`, 0/6, `p = 0.018`) because ~90% of harvested walks were `L=2` | **HER must be strictly hard-tier gated (`k>=3` / `L>=3`) and additive** |
| `troc_v_eapo` (Asymmetric high-entropy Phase-1 DAPO alone) | EAPO (2026) | Countdown 4 seeds: `0.4283` vs `0.4172` (`k2`: `0.938`, `p50`: `0.366`) | Helpful in Phase 1, stacks with additive HER |
| `troc_v_ent_tok` (High-entropy 80/20 token weighting in Phase 2) | Wang et al. (2025) | Countdown 4 seeds: `0.4109` vs `0.4172` (1/4 seeds, `p = 0.43`) | Flat / unnecessary in Phase 2 |
| `troc_v_fork_dpo` (Prefix-aligned fork-token negative contrast in Phase 2) | ForkGRPO / DPO | Countdown 4 seeds: **`0.3214` vs `0.4172`** (0/4 seeds, **`p = 0.018`**) | **Ruled out**: negative off-policy gradients in Phase 2 always hurt |

---

## 4. VerifAI integration experiments (completed)

Four distinct VerifAI integrations were tested across both LLM RLVR Countdown (`troc/scripts/verifai_llm_rlvr.py`, 4 fresh seeds `402-405`, 1,600 groups) and native Scenic `VerifaiRange` CartPole (`troc/scripts/verifai_scenic_control.py`, 6 paired seeds `101-106`, 204,800 steps), plus a smoke-tested Scenic+VerifAI Robosuite Lift harness (`troc/scripts/verifai_scenic_robosuite.py`). Full figure: `troc/figures/fig4_verifai_analysis.png`.

### 4.1 Scenic + VerifAI on CartPole

Data: `troc/results/results_verifai_scenic_cartpole_6seed.csv` (`101-106`) + `troc/results/results_verifai_scenic_cartpole_seeds107_112.csv` (`107-112`), **12 paired seeds total** at 204.8k steps (`ppo_verifai_ce` tested on seeds `101-106`).

| Arm | Exam Random | Exam Adv | Frozen VerifAI Exam | Exam Mean | Live VerifAI-CE Fail Rate |
|---|---:|---:|---:|---:|---:|
| `ppo_dr` (Scenic random, `n=12`) | `0.415` | `0.417` | `0.205` | `0.346` | `0.653` |
| `ppo_verifai_ce` (pure VerifAI-CE + PPO, `n=6`) | `0.347` | `0.349` | `0.038` | `0.245` | `0.714` |
| `troc_uniform` (Scenic random + TROC, `n=12`) | `0.804` | `0.813` | `0.336` | `0.651` | `0.298` |
| `troc_verifai_halton` (VerifAI Halton + TROC, `n=12`) | `0.872` | `0.880` | `0.476` | `0.743` | `0.267` |
| `troc_verifai_mix_ce` (70% Rand + 30% VF-CE + TROC, `n=12`) | **`0.920`** | **`0.922`** | `0.535` | **`0.792`** (`p=0.037` vs TROC-U) | **`0.199`** (`p=0.0014` vs DR) |
| `troc_verifai_mix_mab` (70% Rand + 30% VF-MAB + TROC, `n=12`) | `0.877` | `0.884` | **`0.576`** | `0.779` | `0.227` |

Key takeaways on Scenic physical parameter spaces:
- **Pure VerifAI-CE with plain PPO (`ppo_verifai_ce`) fails (`0.245` vs `0.378` DR on `101-106`)** because adversarial counterexample flooding creates severe covariate shift when the policy has no off-policy consolidation buffer.
- Across all 12 paired seeds, pairing TROC with 70% uniform + 30% VerifAI-CE (`troc_verifai_mix_ce`) significantly outperforms `troc_uniform` on `exam_mean` (**`0.7921` vs `0.6507`**, `+21.7%`, 9/12 seeds, **`p = 0.0372`**), raises `exam_random` to `0.920` (`+14.4%`, `p = 0.051`) and `exam_verifai` to `0.535` (`+59.3%`), and cuts `live_vf_fail` by `-33.2%` (`0.199` vs `0.298`, `p = 0.057`). Against `ppo_dr`, it wins 11/12 seeds on `exam_mean` (`+129.1%`, `p = 0.00139`) and lowers live adversarial failure rate by `-45.4 pp` (`p = 0.00141`).
- **Diagnostic revelation from live VerifAI-CE falsification:** On `ppo_dr`, VerifAI finds failures across ordinary initial conditions (`mean init_range ~ 0.20`). On `troc_*`, VerifAI must push to the extreme physical corner (`init_range ~ 0.26` out of max `0.30`) to trigger failures.

### 4.2 Scenic + VerifAI on Robosuite MuJoCo Lift

Data: `troc/results/results_robosuite_verifai_250k.csv` (4 fresh paired seeds `301-304`, 250,000 steps, Ethan's Scenic Robosuite PR + native 6D `VerifaiRange` + 40-iter live VerifAI-CE falsification audit).

| Arm | In-Domain Random Lift (std) | OOD Hard-Corner Lift | Live VerifAI-CE Fail Rate | Mean Counterexample Radius / Friction |
|---|---:|---:|---:|---:|
| `DR` (PPO on Scenic `VerifaiRange`) | `0.044` (`0.087`) | `0.025` | `0.950` | `0.063` / `0.893` |
| `troc_q_uniform` (`TROC-Q` on uniform Scenic) | `0.663` (`0.279`, `p=0.018` vs DR) | **`0.669`** (`p=0.005` vs DR) | `0.450` (`p=0.043` vs DR) | `0.078` / `0.815` |
| `troc_q_verifai_mix_ce` (70% Unif + 30% VF-CE + `TROC-Q`) | **`0.750`** (`0.074`, `p=0.00079` vs DR) | `0.538` (`p=0.023` vs DR) | **`0.369`** (`p=0.012` vs DR) | `0.070` / `0.764` |

Key takeaways on 7-DoF continuous manipulation:
- Across all 12 paired Robosuite seeds now completed (`101-104`, `201-204`, `301-304`), `TROC-Q` (`troc_q_uniform` / `free_twinq_ppo_v3`) beats PPO `DR` on **12/12 seeds on hard lift**.
- Inside the declared 6D `VerifaiRange` box, `troc_q_verifai_mix_ce` raises in-domain random lift (`0.750` vs `0.663`) and cuts seed std 3.8x (`0.074` vs `0.279`). It beats or ties `troc_q_uniform` on live VerifAI-CE adversarial failure rate on 4/4 seeds (`3W/1T/0L`, `0.369` vs `0.450`, `-18.1%`, `p = 0.205`) and pushes remaining failures toward lower friction (`0.764` vs `0.893` for `DR`).
- Outside the declared `VerifaiRange` box (`hard_mode=1` OOD corner eval), `troc_q_uniform` scored higher (`0.669` vs `0.538`, `p = 0.329`), confirming that VerifAI-CE optimizes inside its declared parameter bounds rather than extrapolating out of bounds.

### 4.3 VerifAI on LLM RLVR Countdown

Data: `troc/results/results_verifai_llm_rlvr_4seed.csv` (4 seeds, 1,600 groups x 8 completions).

| Arm | Mean Acc (`k=2..4`) | Hard Acc (`k=3,4`) | Live VerifAI-CE Fail Rate | Mean Counterexample Target |
|---|---:|---:|---:|---:|
| `dapo_grpo` | `0.298` | `0.136` | `0.908` | `27.9` |
| `troc_v_uniform` | **`0.417`** (`p=0.0001` vs DAPO) | **`0.174`** | **`0.821`** (`4/4` lower vs DAPO) | `29.7` |
| `troc_v_verifai_halton` (quantile-CDF mapped) | `0.403` | `0.161` | `0.854` | `26.6` |
| `troc_v_verifai_ce_zpd` (70% Unif + 30% VF-CE ZPD) | `0.385` | `0.149` | `0.842` | `24.0` |
| `troc_v_verifai_ce_fail` (70% Unif + 30% VF-CE Fail) | `0.374` | `0.136` | `0.850` | `28.0` |

Key takeaways on LLM RLVR prompt spaces:
- Mapping VerifAI's `Box([0, 1]^3)` linearly onto raw `(target/99, max_num/25, spread/24)` dropped `troc_v_verifai_halton` to `0.254` because 75% of the cube held zero valid prompts (`max_num <= 9`, median `target = 11`). Switching to per-`k` empirical-quantile CDF normalization raised `troc_v_verifai_halton` to `0.403`.
- Even with quantile normalization, 100% uniform + `TROC-V` (`0.417` mean, `0.174` hard, `0.821` live VerifAI fail rate) beat every VerifAI training sampler (`Halton`, `CE-ZPD`, `CE-Fail`). Unlike smooth physical boxes in Scenic, arithmetic prompt difficulty is combinatorial rather than smooth in `(target, max_num, spread)`.
- Used as a post-training adversarial falsifier, VerifAI shows `TROC-V` lowers adversarial failure rate by `-8.7 pp` vs DAPO on 4/4 seeds (`0.908 -> 0.821`) while pinpointing that remaining failures concentrate on high-target `k=4` problems (`mean target ~ 28-30` vs dataset median `11`).

---

## 5. Dead ends already ruled out (do not repeat)

1. **Pure task / prompt curriculum shifting without off-policy consolidation:** `Pre-DAPO` (zero-rollout probe on Countdown), `NVL-PLR` / `ARD-ZPD` (on Robosuite and MetaDrive), and delayed late-diversity PLR (on CartPole) either matched or hurt uniform sampling due to task covariate shift.
2. **Over-supervised SFT base models for RLVR:** Pretraining Countdown on 100% optimal solutions pushes base accuracy near `pass@8`. That leaves almost zero RLVR headroom so every RLVR algorithm looks flat. Always use syntax-fluent, low-`pass@1`, high-`pass@8` R1-Zero-style base models.
3. **Unfrozen `actor_logstd` or deterministic `mu(s)` in continuous `TROC-Q`:**
   - Allowing Q-consolidation to update `actor_logstd` (`v1`) caused exploration noise blow-up.
   - Maximizing `Q(s, mu(s))` deterministically (`v2`) caused 1-of-4 seed failure (`seed 101` = `0.000` hard lift) from sharp local Q-peaks.
   - Freezing `actor_logstd` (`detach_std=True`) AND using reparameterized `rsample()` smoothing (`v3`) fixed both (`seed 101` jumped `0.000 -> 0.775`, 8/8 paired wins).
4. **Penalizing `rsample()` out-of-bounds actions in boundary-throttle tasks (MetaDrive):** In tasks needing full `+1.0` throttle, apply any OOB penalty only to `mu(s)`, never to noisy `a_s`.
5. **SIPACL benchmark:** Stopped intentionally because its reward incentivized causing another vehicle to crash or leave the road. All autonomous driving experiments moved to benign `metadrive_safe_highway.scenic`.
6. **Negative off-policy gradients inside Phase 2 (`troc_v_fork_dpo`) and ungated easy-tier HER (`L_her=2` on GraphPlan):** Even bounded snapshot-clipped negative gradients localized strictly to the first diverging 5-token fork window dropped Countdown by `-9.6 pp` (`0/4`, `p = 0.018`). Ungated `L_her = 2` hindsight paths flooded Phase 2 with easy 2-hop paths and hurt GraphPlan `L=3,4` (`0/6`, `p = 0.018`). Always keep Phase 2 positive-only and gate HER strictly to hard tiers (`k >= 3` / `L >= 3`).

---

## 6. Exact next steps to make this NeurIPS / ICML / ICLR publishable

Honest reviewer audit: current results are strong workshop / preliminary evidence, not yet main-track NeurIPS ready because of LLM scale and missing 2025 to 2026 replay baselines. Execute in this order:

1. **Priority 1 (Required for LLM post-training NeurIPS paper): GPU Open-Weights RLVR Benchmark.** Run `Qwen2.5-1.5B` (fast sweep) and `Qwen2.5-7B` (headline result) in `verl`, `TRL`, or `OpenRLHF` on Countdown (TinyZero), GSM8K, and MATH-500, comparing all six arms below at strictly matched rollout token budgets:
   - `GRPO` (uniform)
   - `DAPO` (Dynamic Sampling + Clip-Higher)
   - **`RePO`** (Li et al., arXiv:2506.09340)
   - **`ExGRPO`** (arXiv:2510.02245 / 2510.02425)
   - `Unconstrained RFT Replay + DAPO` (tests whether the moving-snapshot KL cap prevents `pass@k` and entropy drop)
   - **`TROC-V + DAPO`** (our method)
   Track both **`pass@1`** and **`pass@8` / `pass@16` / token entropy** over training. If `TROC-V` matches or beats RePO/ExGRPO on `pass@1` while keeping higher `pass@k` and needing zero behavior log-probs, that is a clear NeurIPS main-conference contribution.
2. **Priority 2 (If keeping continuous robotics as a core claim):**
   - Run **SAC** and **TD3** baselines on `robosuite_lift_var.scenic` (250k steps, same 8 seeds) alongside PPO DR and `TROC-Q` (`free_twinq_ppo_v3`), so reviewers cannot ask "why not just use SAC?"
3. **Priority 3 (Theory / unification tightening):**
   - Derive a clean 1-page monotonic-improvement / drift-bound proposition showing why an ephemeral moving snapshot $\pi_{\text{snap}}$ with exact KL cap $\delta_{\text{KL}}$ bounds off-policy consolidation error per phase without imposing the permanent conservatism of a fixed $\pi_{\text{ref}}$ penalty.
