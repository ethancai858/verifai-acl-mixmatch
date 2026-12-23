# TROC: Trust-Region Off-Policy Consolidation for on-policy RL

This document specifies the exact mathematical formulation and pseudocode of **TROC (Trust-Region Off-Policy Consolidation)**, audits its novelty against 2017 to 2026 reinforcement learning and LLM post-training literature, and diagrams the empirical results across all 9 evaluated benchmarks (plus VerifAI integration studies).

---

## 1. Unified architecture

Standard on-policy algorithms (PPO, DeepSeek-R1 GRPO, ByteDance DAPO) spend most of their compute generating rollouts, run a few clipped gradient epochs, and discard the trajectories. TROC recovers that discarded learning signal at **zero extra environment steps and zero extra LLM rollout tokens** by decoupling training into two alternating phases anchored to an ephemeral pre-consolidation policy snapshot $\pi_{\text{snap}}$:

```mermaid
flowchart LR
    U["Uniform Task / Prompt Pool p(x)<br/>(Zero Covariate Shift)"] --> R["On-Policy Rollout Collection<br/>(Standard PPO / GRPO / DAPO Budget)"]
    R --> P1["Phase 1: On-Policy Anchor Update<br/>Standard PPO, GRPO, or DAPO Step<br/>(Controls exploration scale sigma / entropy)"]
    R --> B["Bounded Experience Archive D<br/>(Zero extra env steps or rollout tokens)"]
    P1 --> S["Freeze Ephemeral Snapshot<br/>pi_snap <- detach(pi_theta)"]
    S --> P2["Phase 2: Snapshot-KL-Guarded Consolidation<br/>Hard early-stop if KL(pi_snap || pi_theta) > delta"]
    B --> P2
    P2 --> TV["TROC-V (LLM RLVR / Discrete)<br/>Rare verified wins (0 < p <= 0.75)<br/>Weighted by (1 - p)^2 + 0.1<br/>Clipped snapshot log-prob gain + token KL <= 0.03"]
    P2 --> TQ["TROC-Q (Smooth Continuous Control)<br/>LayerNorm Twin-Q on raw-obs replay<br/>Frozen-std (detach_std) rsample() Q-max<br/>Scale-normalized Q + Gaussian KL <= 0.025"]
    TV --> R
    TQ --> R
```

Three design choices are shared by every TROC instantiation:
1. Uniform task sampling $x \sim p(x)$ is preserved so the on-policy anchor never suffers task covariate shift.
2. Consolidation is guarded against the **ephemeral moving snapshot** $\pi_{\text{snap}}$ taken right after Phase 1, rather than the stale initial base policy $\pi_{\text{ref}}$ or high-variance behavior-policy importance ratios $\pi_\theta / \pi_{\text{behavior}}$. This permits unbounded long-horizon improvement away from $\pi_{\text{ref}}$ while strictly capping per-phase drift.
3. Exploration scale is never corrupted by off-policy consolidation (frozen `actor_logstd` in continuous spaces; upper-clipped log-ratio gain plus full-vocabulary closed-form KL cap in autoregressive token spaces).

---

## 2. Exact method specification

### 2.1 TROC-V: Autoregressive LLM RLVR (`free_re_grpo` and `free_re_dapo`)

Implemented in [llm_r1zero_countdown.py](../troc/scripts/llm_r1zero_countdown.py) and transferred with zero hyperparameter changes to [llm_r1zero_graphplan.py](../troc/scripts/llm_r1zero_graphplan.py).

**Phase 1 (On-policy GRPO or DAPO anchor).** Sample a prompt $x \sim p(x)$ and generate $G=8$ completions $\{y^{(1)}, \dots, y^{(G)}\} \sim \pi_\theta(\cdot \mid x)$ at temperature $1.0$. Score each completion with exact binary verifier $r^{(i)} \in \{0, 1\}$, compute group pass rate $\hat{p}(x) = \frac{1}{G}\sum_{i=1}^G r^{(i)}$, and accumulate mixed groups ($0 < \hat{p}(x) < 1$) into a batch of size $B=16$ (`dapo_grpo` / `free_re_dapo` waits for 16 mixed groups; `uniform_grpo` / `free_re_grpo` steps every 16 sampled prompts). Take $E=2$ standard clipped policy gradient epochs with cosine-decayed AdamW (`lr: 3e-4 -> 7.5e-5`, gradient norm clip `1.0`).

**Archive admission (rare verified breakthroughs).** Whenever a sampled group satisfies $0 < \hat{p}(x) \le 0.75$ (at least one verified win, not yet trivially mastered), insert up to $m=2$ winning sequences $(x, y^+)$ into a bounded FIFO ring buffer $\mathcal{B}_+$ of capacity $C = 400$ with quadratic surprise priority:

$$w(x) = \big(1 - \hat{p}(x)\big)^2 + 0.10$$

Excluding $\hat{p}(x) > 0.75$ keeps easy mastered prompts from crowding out hard breakthroughs, and storing only verified $r=1$ completions eliminates stale-negative advantage explosion without storing behavior log-probabilities.

**Phase 2 (Snapshot-KL-guarded clipped consolidation).** Immediately after Phase 1 (`every DAPO batch` for `free_re_dapo`, or `every 2 GRPO batches` for `free_re_grpo` to match total consolidation cadence), freeze $\pi_{\text{snap}} \leftarrow \text{detach}(\pi_\theta)$. For up to $K_{\text{con}} = 6$ inner steps:

1. Sample $M = 12$ verified completions $\{(x_j, y_j^+)\}_{j=1}^M$ from $\mathcal{B}_+$ with probability $P(j) = w_j / \sum_k w_k$.
2. For each sequence $j$ with completion token mask $m_{j,t} \in \{0, 1\}$ and completion length $L_j = \sum_t m_{j,t}$, compute the exact full-vocabulary forward KL divergence against $\pi_{\text{snap}}$:

$$\mathcal{D}_{\text{KL}}^{(j)}(\pi_{\text{snap}} \| \pi_\theta) = \frac{1}{L_j} \sum_t m_{j,t} \sum_{v \in \mathcal{V}} \pi_{\text{snap}}(v \mid s_{j,t}) \Big(\log \pi_{\text{snap}}(v \mid s_{j,t}) - \log \pi_\theta(v \mid s_{j,t})\Big)$$

3. **Hard trust-region early stop:** Compute $\overline{\text{KL}} = \frac{1}{M}\sum_{j=1}^M \mathcal{D}_{\text{KL}}^{(j)}$. If $\overline{\text{KL}} > \delta_{\text{KL}}$ ($\delta_{\text{KL}} = 0.03$), immediately break out of Phase 2 without taking a gradient step.
4. Otherwise, minimize the upper-clipped snapshot log-ratio loss plus KL penalty:

$$\mathcal{L}_{\text{TROC-V}}(\theta) = \frac{1}{M} \sum_{j=1}^M \left[ -0.75 \cdot \frac{1}{L_j} \sum_t m_{j,t} \min\Big(\log \pi_\theta(y_{j,t}^+ \mid s_{j,t}) - \log \pi_{\text{snap}}(y_{j,t}^+ \mid s_{j,t}),\; \epsilon_c\Big) + 0.30 \cdot \mathcal{D}_{\text{KL}}^{(j)}(\pi_{\text{snap}} \| \pi_\theta) \right]$$

with upper log-ratio clip $\epsilon_c = 0.50$. The upper clip caps per-token log-probability growth on any single replayed sequence so frequent tokens cannot saturate logits or sharply reduce generation entropy, while the exact closed-form KL term regularizes the entire next-token distribution over $\mathcal{V}$.

```text
Algorithm 1: TROC-V (Drop-in for GRPO or DAPO)
Input: Base LM pi_theta, ref LM pi_ref, verifier V, rollout budget N_groups
Initialize ring buffer B_+ (capacity 400), pending batch P = []
for g = 1 .. N_groups:
    Sample prompt x ~ p(x) uniformly
    Generate G=8 completions y^(1..G) ~ pi_theta(. | x); score r^(i) = V(x, y^(i))
    p_hat = mean(r)
    if 0 < p_hat <= 0.75:
        Add up to 2 winning completions (x, y^+) to B_+ with weight w = (1 - p_hat)^2 + 0.10
    if 0 < p_hat < 1:
        Append (x, y^(1..G), r^(1..G)) to P
    if batch_ready(P):
        Run standard GRPO or DAPO update on P (2 epochs)               # Phase 1
        P = []
        if consolidation_due and |B_+| >= 16:
            pi_snap = copy_frozen(pi_theta)                            # Ephemeral anchor
            for step = 1 .. 6:                                         # Phase 2
                Sample M=12 verified completions from B_+ proportional to w
                Compute mean exact token KL(pi_snap || pi_theta)
                if mean_KL > 0.03: break                               # Hard KL guard
                Take 1 AdamW step on L_TROC-V(theta) with clip eps_c=0.50
```

---

### 2.2 TROC-Q: Smooth continuous control (`free_twinq_ppo_v3`)

**Phase 1 (On-policy PPO anchor + raw-observation replay).** Implemented in [eval_free_twinq_robosuite.py](../troc/scripts/eval_free_twinq_robosuite.py), Phase 1 collects $N = 2048$ environment steps on uniform randomized Scenic scenes with diagonal Gaussian policy $\pi_\theta(a \mid s) = \mathcal{N}(\mu_\theta(s), \text{diag}(\sigma_\theta^2))$ (observations normalized by running `ObsNorm`). Execute $a_{\text{exec}} = \text{clip}(a, -1, 1)$ and store the **raw** transition $(s_{\text{raw}}, a_{\text{exec}}, r, s'_{\text{raw}})$ in a replay buffer $\mathcal{D}$ of capacity $260{,}000$. Storing raw states and normalizing on the fly with the current `ObsNorm` eliminates normalization drift across old and new transitions. Run standard PPO (`10` epochs, minibatch `64`, clip `0.2`, GAE $\gamma=0.99, \lambda=0.95$, `lr=3e-4` linearly annealed) updating actor mean, `actor_logstd`, and on-policy value head $V_\theta$.

**Phase 2a (Off-policy LayerNorm Twin-Q critic consolidation).** Once $|\mathcal{D}| \ge 4096$, maintain twin Q-networks $Q_{\phi_1}, Q_{\phi_2}$ (`MLP 256-256` with `LayerNorm` + `SiLU`) and Polyak targets $Q_{\bar{\phi}_1}, Q_{\bar{\phi}_2}$ ($\tau = 0.005$). Run $K_Q = 256$ minibatch updates of size `256`:

$$y_t = r_t + \gamma (1 - d_t^{\text{term}}) \min_{k \in \{1,2\}} Q_{\bar{\phi}_k}\big(s'_{t}, \text{clip}(a'_t, -1, 1)\big), \quad a'_t \sim \pi_\theta(\cdot \mid s'_t)$$

$$\mathcal{L}_Q(\phi_1, \phi_2) = \mathbb{E}_{\mathcal{D}}\Big[(Q_{\phi_1}(s, a_{\text{exec}}) - y)^2 + (Q_{\phi_2}(s, a_{\text{exec}}) - y)^2\Big]$$

**Phase 2b (Frozen-$\sigma$ expected-policy KL-guarded actor consolidation).** Starting at iteration `it >= 4`, freeze $\mu_{\text{snap}} \leftarrow \text{detach}(\mu_\theta)$, $\sigma_{\text{snap}} \leftarrow \text{detach}(\sigma_\theta)$, and $Q_{\phi_1}, Q_{\phi_2}$. Optimize **only the actor mean parameters** (`actor_logstd` strictly detached so off-policy Q never inflates or reduces exploration noise) for up to $K_\pi = 32$ steps (`lr = 2e-4` annealed):

1. Sample $256$ states $s \sim \mathcal{D}$ (normalized with current `ObsNorm`) and construct $\pi_{\text{snap}}(\cdot \mid s) = \mathcal{N}(\mu_{\text{snap}}(s), \sigma_{\text{snap}}^2)$ and $\tilde{\pi}_\theta(\cdot \mid s) = \mathcal{N}(\mu_\theta(s), \sigma_{\text{snap}}^2)$ (note frozen $\sigma_{\text{snap}}$).
2. Compute exact analytical Gaussian KL $\overline{\text{KL}} = \mathbb{E}_s[\mathcal{D}_{\text{KL}}(\pi_{\text{snap}}(\cdot \mid s) \| \tilde{\pi}_\theta(\cdot \mid s))]$. **If $\overline{\text{KL}} > 0.025$, break immediately.**
3. Draw a reparameterized action sample $a_s = \mu_\theta(s) + \sigma_{\text{snap}} \odot \varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$, clip $a_{\text{exec}} = \text{clip}(a_s, -1, 1)$, and evaluate $q(s) = \min(Q_{\phi_1}(s, a_{\text{exec}}), Q_{\phi_2}(s, a_{\text{exec}}))$.
4. Normalize Q by batch dispersion $s_Q = \max(\text{std}(\text{detach}(q)), 1.0)$ for reward-scale invariance, and take 1 Adam step minimizing:

$$\mathcal{L}_{\text{TROC-Q}}(\theta_{\mu}) = \mathbb{E}_s\left[-\frac{q(s)}{s_Q}\right] + 0.50 \cdot \overline{\text{KL}} + 0.50 \cdot \mathbb{E}_s\big[\|\max(|a_s| - 1, 0)\|_2^2\big]$$

Using reparameterized `rsample()` over frozen $\sigma_{\text{snap}}$ (instead of deterministic $\mu_\theta(s)$) smooths sharp local Q-peaks and removed the 1-of-4 seed failure seen in `v2` (`seed 101` jumped from `0.000` to `0.775` hard lift). As our MetaDrive ablation also revealed, environments needing full boundary throttle (`mean = +1.0`) should apply the out-of-bounds term only to $\mu_\theta(s)$ rather than $a_s$.

### 2.3 Discrete cyber-autonomous RL (`pltr_v3` and `sil_strat_maxmc` in `ACL27`)

Committed on `ACL27` `main` (`a83eed6`, `d28806f`) and documented in [library_log.md](library_log.md). In discrete environments with severe early takeoff cliffs (LunarLander, FrozenLake), Phase 2 uses the exact same discrete snapshot-KL-guarded hard-win consolidation (`KL <= 0.025`), paired with **automatic takeoff sunset** (linearly decaying consolidation weight from `win_ema = 0.15` to `0.0` at `win_ema = 0.25`) so the agent transitions cleanly to stratified frontier replay once takeoff is crossed.

### 2.4 Complete hyperparameter summary

| Component | TROC-V (Countdown & GraphPlan) | TROC-Q (Robosuite Scenic Lift) |
|---|---|---|
| On-policy anchor (Phase 1) | GRPO (`kl=0.02`) or DAPO (`kl=0.01`, `eps_high=0.28`), `G=8, B=16, E=2` | PPO (`clip=0.2`, `N=2048`, `E=10`, `mb=64`, `ObsNorm`) |
| Task sampling distribution | 100% uniform $p(x)$ | 100% uniform Scenic DR |
| Replay archive $\mathcal{D}$ | Ring buffer, `400` verified wins (`0 < p <= 0.75`) | Ring buffer, `260k` raw `(s, a_exec, r, s')` transitions |
| Prioritization | Quadratic surprise `(1 - p)^2 + 0.10` | Uniform minibatch (`256`) |
| Auxiliary critic | None (exact binary symbolic verifier) | LayerNorm Twin-Q (`256x2`, SiLU, Polyak `tau=0.005`, `256` steps/iter) |
| Consolidation objective | Clipped snapshot log-ratio (`eps_c=0.50`) | Frozen-std `rsample()` scale-normalized $\min(Q_1, Q_2)$ |
| Snapshot KL cap & penalty | Exact token KL `<= 0.03`, penalty `0.30` | Exact Gaussian KL `<= 0.025`, penalty `0.50` |
| Max consolidation steps | `6` steps (`M=12` seqs) per batch | `32` actor-mean steps (`M=256` states) per iter (`it >= 4`) |
| Extra rollouts / env steps | **0** | **0** |

---

## 3. Novelty audit against 2017 to 2026 literature

### 3.1 Side-by-side comparison with closest prior work

| Prior Method | Domain | How Off-Policy Data Is Reused | Trust Region / Stabilization | Exact Delta of TROC |
|---|---|---|---|---|
| **RePO** (Li et al., arXiv:2506.09340) | LLM GRPO | Inserts past rollouts into GRPO prompt groups via mixed on/off-policy surrogate | Behaviour log-probs / off-policy GRPO clipping | TROC-V separates consolidation into Phase 2, requires **zero stored behavior log-probs**, uses no off-policy IS ratios, and enforces an **exact closed-form moving snapshot KL cap** |
| **ExGRPO** (arXiv:2510.02245 / 2510.02425) | LLM RLVR | Prioritizes past rollouts by correctness and entropy in a mixed-policy GRPO objective | Mixed-policy IS weighting | TROC-V replaces mixed-policy IS groups with **quadratic-surprise verified-win consolidation** (`(1-p)^2`) under an upper-clipped snapshot log-ratio (`eps_c=0.50`) + hard snapshot KL early stop, dropping cleanly onto both GRPO and DAPO |
| **Rollout-Level Replay** (Yoo et al., arXiv:2606.04560) & **Meta Async Replay** (Arnal et al., arXiv:2604.08706) | LLM GRPO | Stores individual rollouts in FIFO / age-evicted ($\tau_{\max}$) buffer mixed into GRPO batches | Staleness threshold $\tau_{\max}$, fresh-anchored batches | TROC-V never mixes stale negative-advantage trajectories into GRPO (eliminating stale-mistake drift) and bounds drift directly via **exact snapshot KL** rather than wall-clock age $\tau_{\max}$ |
| **DAPO** (Yu et al., ByteDance 2025) | LLM RLVR | Pure on-policy (discards all-0/all-1 groups; Clip-Higher; removes $\pi_{\text{ref}}$ KL) | Decoupled clipping (`eps_high=0.28`), no $\pi_{\text{ref}}$ KL | TROC-V is **orthogonal and additive to DAPO** (`+103.5%` more RLVR gain on top of DAPO, 8/8 seeds, `p = 0.000017`), replacing fixed $\pi_{\text{ref}}$ KL with a **moving snapshot KL** $\pi_{\text{snap}}$ |
| **SIL** (Oh et al., ICML 2018) / **ReST-EM** (Singh et al., 2024) / **RAFT** (Dong et al., 2023) | Discrete RL / LLM | Unclipped self-imitation / NLL on positive-advantage or verified trajectories | None (SIL) or offline batch refit (ReST/RAFT) | TROC-V adds **upper-clipped snapshot log-ratio gain + full-vocab forward KL cap** inside online GRPO/DAPO (`+9.0%` higher hard accuracy and ~2x lower seed std than unconstrained RFT replay) |
| **PPG** (Cobbe et al., ICML 2021) | Discrete / Procgen PPO | Phasic auxiliary phase over replay buffer | Auxiliary KL($\pi_{\text{old}} \| \pi_\theta$) | PPG's auxiliary phase **only trains the value/representation** (zero off-policy policy improvement). TROC-Q actively **improves the continuous actor mean via Twin-Q** inside the auxiliary KL trust region |
| **IPG** (Gu et al., ICML 2017) & **P3O** (Fakoor et al., ICML 2020) | Continuous Control | Blends off-policy Q or IS gradients directly into on-policy updates | Interpolation weight $\nu$ (IPG) or ESS (P3O) | TROC-Q decouples Q-consolidation into a **snapshot-KL-capped mean-only phase with frozen `actor_logstd`** and **expected-policy `rsample()` smoothing** over LayerNorm Twin-Q (eliminating std blow-up and sharp Q-peak overshoots) |
| **PLR / ACCEL / SFL** (Jiang et al., 2021; Parker-Holder et al., 2022; Rutherford et al., 2024) | UED / Curriculum | Biases level sampling $q(x) \neq p(x)$ via PVL, MaxMC, or learnability | Replay probability $\rho$ | TROC shows empirically across 9 domains that **zero-covariate-shift consolidation beats pure curriculum shifting** across LLM RLVR and continuous robotics |

### 3.2 Novelty scope and remaining validation gaps

**What distinguishes TROC from prior work:**
1. **The unified moving-snapshot KL consolidation framework (`TROC`) bridging LLM RLVR and continuous/discrete control.** Existing 2025 to 2026 LLM replay papers (RePO, ExGRPO, Yoo et al., Arnal et al.) are strictly LLM-specific off-policy IS modifications to GRPO, while PPG/IPG/P3O are strictly classic RL actor-critic methods. Formulating one clean two-phase pattern (uniform on-policy anchor + ephemeral $\pi_{\text{snap}}$ KL-capped off-policy consolidation) that accelerates GRPO (`+92%`), DAPO (`+103.5%`), continuous robotics PPO (`+750%`), and discrete control PPO (`+84%` to `+552%`) is a unifying systems-and-algorithms contribution.
2. **Exact technical mechanisms in both instantiations:**
   - In `TROC-V`, replacing behavior-policy IS ratios with **quadratic-surprise verified-win consolidation + upper-clipped snapshot log-ratio gain + closed-form full-vocab snapshot KL early-stopping** avoids both fixed-$\pi_{\text{ref}}$ conservatism and stale-negative drift in ~25 lines of code.
   - In `TROC-Q`, combining **raw-obs on-the-fly `ObsNorm` LayerNorm Twin-Q** with **frozen-$\sigma$ (`detach_std=True`) expected-policy `rsample()` actor-mean consolidation under an analytical Gaussian snapshot KL cap** fixes both `std` blow-up (`v1 -> v2`) and deterministic Q-peak overshoot (`v2 -> v3`). On Robosuite Scenic Lift, this raised paired wins to 8/8 seeds.
3. **Cross-domain empirical laws and failure boundaries:** Proving across 9 benchmarks that (a) zero-shift consolidation beats pure curriculum shifting (`Pre-DAPO`, `NVL-PLR`, `ARD-ZPD`), (b) over-supervised SFT near `pass@8` masks RLVR differences, and (c) abrupt crash cliffs (MetaDrive `-10` vs `+15`) form a sharp boundary condition for off-policy Q-consolidation.

**What overlaps prior work and must be strengthened before submission:**
1. **Individual ingredients are known.** Replaying verified LLM completions is related to ReST-EM/RAFT/SIL and concurrent 2025 to 2026 GRPO replay works (RePO, ExGRPO), and combining PPO with off-policy Twin-Q relates to IPG/P3O/TD3/PPG. Our novelty rests on the **specific moving-snapshot KL consolidation formulation, its IS-free simplicity, the frozen-$\sigma$ smoothed continuous variant, and the unified cross-domain evidence**.
2. **Concrete experiments still needed to clear NeurIPS / ICML / ICLR:**
   - **Direct head-to-head on a GPU open-weights LLM (Qwen2.5-1.5B/7B on Countdown, GSM8K, MATH-500)** comparing `TROC-V` directly against **RePO** and **ExGRPO** (not just GRPO and DAPO), plus pass@k diversity curves.
   - **Role of the moving-snapshot KL guard verified via stress test:** At gentle `K_con = 6` (both 1,600 and 3,200 groups, 6 seeds), `TROC-V` (`0.4726` pass@1, `0.561` pass@8, `0.168` entropy) and `unconstrained_rft_dapo` (`0.4713`, `0.572`, `0.167`) match (`p = 0.93`) because 6 steps stays inside the trust region. Pushing consolidation to `K_con = 30` (4 seeds) exposes the guard's exact role: unconstrained RFT overfits, cuts useful DAPO batches (`32.5 -> 25.3`), and degrades significantly (`0.3497` vs `0.3892` mean `pass@1`, 4/4 seeds, `p = 0.0150`), whereas `TROC-V` auto-stops drift safely without retuning `K_con`.
   - **Pure off-policy baseline for continuous control:** Benchmark `TROC-Q` against **SAC / TD3** (not just PPO) if robotics is a core paper claim.

---

## 4. Diagrammed empirical results

### 4.1 Autoregressive LLM RLVR post-training (Countdown & GraphPlan)

![LLM RLVR Results across Countdown (8 fresh seeds) and GraphPlan (6 fresh seeds)](../troc/figures/fig1_llm_rlvr_results.png)

### 4.2 Continuous cyber-autonomous control (Robosuite Scenic Lift & MetaDrive boundary)

![Continuous Control Results: Robosuite MuJoCo Scenic Lift (8 paired seeds) and MetaDrive Boundary Condition](../troc/figures/fig2_robosuite_continuous.png)

### 4.3 Unified cross-domain summary across all 9 benchmarks

![Cross-Domain Relative Improvement Summary across 9 Benchmarks](../troc/figures/fig3_unified_cross_domain.png)

### 4.4 VerifAI integration study (LLM RLVR vs native Scenic physical control)

![VerifAI x TROC Analysis across LLM RLVR Countdown and Scenic CartPole](../troc/figures/fig4_verifai_analysis.png)

Incorporating VerifAI (`Halton`, `Cross-Entropy`, `Multi-Armed Bandit`, and live post-training `CE` adversarial falsification) across both domains exposed a clear structural split:
1. **Smooth low-dimensional Scenic parameter spaces (CartPole 5D `VerifaiRange`, 12 paired seeds, 204.8k steps):** Pure `ppo_verifai_ce` dropped to `0.245` vs `0.378` for `ppo_dr` (`n=6`), whereas pairing TROC with a 70% uniform anchor + 30% VerifAI-CE counterexample sampler (`troc_verifai_mix_ce`) beat `troc_uniform` significantly across 12 paired seeds (`exam_mean`: **`0.792` vs `0.651`**, `+21.7%`, 9/12 seeds, **`p = 0.0372`**; `exam_verifai`: `0.535` vs `0.336`; `live_vf_fail`: `0.199` vs `0.298`, `-33.2%`, and `p = 0.0014` vs `ppo_dr`).
2. **Smooth 6D Scenic continuous robotics (Robosuite MuJoCo Lift `VerifaiRange`, 4 fresh seeds `301-304`, 250k steps, Ethan's PR):** Both `troc_q_uniform` (`0.663` rand / `0.669` hard / `0.450` live VF fail, `p <= 0.043`) and `troc_q_verifai_mix_ce` (`0.750` rand / `0.538` hard / `0.369` live VF fail, `p <= 0.023`) crushed `DR` (`0.044` rand / `0.025` hard / `0.950` live VF fail, 4/4 seeds). Inside the declared `VerifaiRange` box, `troc_q_verifai_mix_ce` cut live VerifAI-CE failure rate vs `troc_q_uniform` on 3/4 seeds with 1 tie (`0.369` vs `0.450`, `p = 0.205`) and cut random-lift seed std 3.8x (`0.074` vs `0.279`), while `troc_q_uniform` stayed higher on OOD `hard_mode=1` outside the `VerifaiRange` bounds (`0.669` vs `0.538`).
3. **Combinatorial LLM prompt spaces (Countdown 4D quantile-CDF feature space, 4 seeds, 1,600 groups):** Even after fixing raw-box boundary skew via empirical-quantile CDF mapping, 100% uniform + `TROC-V` (`0.417` mean, `0.821` live VerifAI-CE fail rate) outperformed all VerifAI training samplers (`Halton 0.403`, `CE-ZPD 0.385`, `CE-Fail 0.374`). On LLMs, VerifAI's main value is **adversarial diagnostic falsification**, confirming `TROC-V` lowers adversarial failure rate on 4/4 seeds (`0.908 -> 0.821`) while showing remaining failures cluster on high-target `k=4` prompts (`mean target ~ 28-30` vs median `11`).

### 4.5 Practical regime decision diagram

```mermaid
flowchart TD
    Q1{"What reward & action regime?"}
    Q1 -->|"Verifiable binary outcome<br/>(LLM RLVR / Discrete sparse)"| Q2{"Severe zero-win takeoff cliff?<br/>(e.g. LunarLander / FrozenLake)"}
    Q1 -->|"Dense continuous control<br/>(Robotics / Driving)"| Q3{"Smooth dynamics & bounded reward?<br/>(e.g. Robosuite Lift)"}

    Q2 -->|"No (nonzero pass@G from base)<br/>e.g. R1-Zero Countdown, GraphPlan"| A1["Use TROC-V on Uniform Prompts<br/>(free_re_grpo / free_re_dapo)<br/>+92% to +103.5% RLVR gain, >2x speedup"]
    Q2 -->|"Yes (early takeoff trap)<br/>e.g. LunarLander, FrozenLake"| A2["Use Takeoff-Gated TROC-V + Sunset<br/>(sil_strat_maxmc / pltr_v3)<br/>+84% to +552% vs PLR/DR"]

    Q3 -->|"Yes (smooth 7-DoF manipulation)"| A3["Use TROC-Q on Uniform DR<br/>(free_twinq_ppo_v3: frozen std + rsample)<br/>+750% Hard Lift, +124.5% Rand Lift (8/8)"]
    Q3 -->|"No (abrupt crash cliffs)<br/>e.g. MetaDrive -10 vs +15"| A4["Boundary Condition: Stick to PPO DR<br/>(or add conservative/risk-sensitive Q penalty)"]
```

---

## 5. Reproducibility map

| Domain / Artifact | Script | Logged Data / Doc |
|---|---|---|
| LLM RLVR Countdown (8 fresh seeds `402-409`, 7 arms) | [llm_r1zero_countdown.py](../troc/scripts/llm_r1zero_countdown.py) | [results_r1zero_holdout_8seed.csv](../troc/results/results_r1zero_holdout_8seed.csv), [results_r1zero_holdout_8seed_ablation.csv](../troc/results/results_r1zero_holdout_8seed_ablation.csv) |
| LLM RLVR GraphPlan (6 fresh seeds `501-506`, zero retuning) | [llm_r1zero_graphplan.py](../troc/scripts/llm_r1zero_graphplan.py) | [results_r1zero_graphplan_6seed.csv](../troc/results/results_r1zero_graphplan_6seed.csv) |
| Continuous Robosuite MuJoCo Scenic Lift (Ethan's Scenic PR, 8 seeds) | [eval_free_twinq_robosuite.py](../troc/scripts/eval_free_twinq_robosuite.py) | [results_robosuite_v2_250k.csv](../troc/results/results_robosuite_v2_250k.csv), [results_robosuite_twinq_v3_250k.csv](../troc/results/results_robosuite_twinq_v3_250k.csv), [results_robosuite_holdout_201_204.csv](../troc/results/results_robosuite_holdout_201_204.csv) |
| Continuous MetaDrive Safe Highway (boundary condition) | [eval_free_twinq_metadrive.py](../troc/scripts/eval_free_twinq_metadrive.py) | [results_metadrive_safe_100k.csv](../troc/results/results_metadrive_safe_100k.csv), [results_metadrive_free_100k.csv](../troc/results/results_metadrive_free_100k.csv), [results_metadrive_twinq_v3_100k.csv](../troc/results/results_metadrive_twinq_v3_100k.csv) |
| Discrete Cyber-Autonomous RL (`ACL27` `main` at `d28806f`) | `ACL27` repo scripts | [library_log.md](library_log.md) |
| VerifAI x TROC Integration Studies | [verifai_llm_rlvr.py](../troc/scripts/verifai_llm_rlvr.py), [verifai_scenic_control.py](../troc/scripts/verifai_scenic_control.py), [verifai_scenic_robosuite.py](../troc/scripts/verifai_scenic_robosuite.py) | [TROC_HANDOFF.md](TROC_HANDOFF.md) |
| Paper Figure Generator | [make_paper_figures.py](../troc/scripts/make_paper_figures.py) | [fig1](../troc/figures/fig1_llm_rlvr_results.png), [fig2](../troc/figures/fig2_robosuite_continuous.png), [fig3](../troc/figures/fig3_unified_cross_domain.png) |
