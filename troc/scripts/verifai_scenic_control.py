"""Scenic + VerifAI x TROC Study on ACL27 CartPole.

Uses real Scenic (`acl_bench/envs/cartpole.scenic` with VerifaiRange) and real VerifAI
samplers (`random`, `halton`, `ce`, `mab`) through `scenic.scenarioFromFile(...)`, graded on
ACL27's official frozen `random`, `custom`, and `verifai` exam suites PLUS a live post-training
VerifAI Cross-Entropy falsification audit (80 iters x 3 starts) that discovers worst-case
physical failure modes per trained agent.

Arms (matched 614,400 simulator steps, paired seeds):
  1. ppo_dr             : Standard PPO + Scenic random sampler.
  2. ppo_verifai_ce     : Standard PPO + Scenic VerifAI-CE counterexample sampler.
  3. troc_uniform       : Scenic random + discrete TROC-V snapshot-KL verified-win consolidation.
  4. troc_verifai_halton: Scenic VerifAI Halton low-discrepancy coverage + TROC consolidation.
  5. troc_verifai_mix_ce: 70% Scenic random + 30% Scenic VerifAI-CE counterexample mining + TROC.
  6. troc_verifai_mix_mab: 70% Scenic random + 30% Scenic VerifAI-MAB UCB mining + TROC.
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scenic
import torch
import torch.nn.functional as F
from dotmap import DotMap
from torch import nn, optim

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from acl_bench import envs
from acl_bench.exam.grader import grade
from acl_bench.exam.sets import load_sets
from acl_bench.ppo import Agent

ARMS = (
    "ppo_dr",
    "ppo_verifai_ce",
    "troc_uniform",
    "troc_verifai_halton",
    "troc_verifai_mix_ce",
    "troc_verifai_mix_mab",
)


def load_scenic_verifai_sampler(kind: str, scenic_file: str):
    """Load Scenic scenario backed by VerifAI's random, halton, ce, or mab sampler."""
    if kind in ("random", "halton"):
        params = {"verifaiSamplerType": kind}
    elif kind in ("ce", "mab"):
        params = {
            "verifaiSamplerType": kind,
            "verifaiSamplerParams": DotMap(
                alpha=0.9,
                thres=0.0,
                cont=DotMap(buckets=5, dist=None),
                disc=DotMap(dist=None),
            ),
        }
    else:
        raise ValueError(f"Unknown sampler kind: {kind}")
    return scenic.scenarioFromFile(scenic_file, params=params, mode2D=True)


def draw_task(scenario, param_names: tuple[str, ...], feedback: float | None = None) -> dict:
    scene, _ = scenario.generate(feedback=feedback)
    return {name: float(scene.params[name]) for name in param_names}


def discrete_troc_consolidation(
    agent: Agent,
    opt: optim.Optimizer,
    win_buf: list[tuple[np.ndarray, np.ndarray, float]],
    rng: np.random.Generator,
    n_steps: int = 8,
    batch_size: int = 256,
    kl_cap: float = 0.025,
) -> int:
    """Discrete TROC-V: snapshot-KL-guarded clipped log-ratio consolidation on verified surviving transitions."""
    snap = copy.deepcopy(agent.actor)
    for p_ in snap.parameters():
        p_.requires_grad_(False)
    weights = np.array([x[2] for x in win_buf], dtype=np.float64)
    weights /= weights.sum()
    done = 0
    for _ in range(n_steps):
        ep_idxs = rng.choice(len(win_buf), size=min(8, len(win_buf)), replace=True, p=weights)
        obs_chunks, act_chunks = [], []
        for ei in ep_idxs:
            o_arr, a_arr, _ = win_buf[int(ei)]
            k = min(len(o_arr), max(1, batch_size // len(ep_idxs)))
            sel = rng.integers(0, len(o_arr), size=k)
            obs_chunks.append(o_arr[sel])
            act_chunks.append(a_arr[sel])
        t_obs = torch.as_tensor(np.concatenate(obs_chunks, axis=0), dtype=torch.float32)
        t_act = torch.as_tensor(np.concatenate(act_chunks, axis=0), dtype=torch.long)
        with torch.no_grad():
            slp_all = F.log_softmax(snap(t_obs), dim=-1)
            sp = slp_all.exp()
            s_act_lp = slp_all.gather(-1, t_act.unsqueeze(-1)).squeeze(-1)
        lp_all = F.log_softmax(agent.actor(t_obs), dim=-1)
        act_lp = lp_all.gather(-1, t_act.unsqueeze(-1)).squeeze(-1)
        kl = (sp * (slp_all - lp_all)).sum(-1).mean()
        if float(kl.detach()) > kl_cap:
            break
        pg = -torch.clamp(act_lp - s_act_lp, max=0.50).mean()
        loss = 0.50 * pg + 0.50 * kl
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        opt.step()
        done += 1
    return done


def live_verifai_falsification_audit(
    env_spec,
    agent: Agent,
    seed: int,
    n_iters: int = 80,
    starts_per_task: int = 3,
) -> dict[str, float]:
    """Run a live VerifAI-CE falsifier directly against the trained agent via Scenic."""
    random.seed(seed * 733 + 11)
    np.random.seed(seed * 733 + 11)
    rng = np.random.default_rng(seed * 733 + 19)
    ce_scen = load_scenic_verifai_sampler("ce", env_spec.SCENIC_FILE)

    feedback = None
    total_fail = 0.0
    fail_rows = []
    for _ in range(n_iters):
        task = draw_task(ce_scen, env_spec.PARAM_ORDER, feedback=feedback)
        row = np.array([task[k] for k in env_spec.PARAM_ORDER], dtype=np.float64)
        s0 = env_spec.sample_starts(row, starts_per_task, rng)
        params = np.tile(row, (starts_per_task, 1))
        succ = float(grade(env_spec, agent, params, s0)[0].mean())
        feedback = succ - 0.5
        total_fail += 1.0 - succ
        if succ < 0.5:
            fail_rows.append(row)

    out = {
        "live_vf_fail_rate": round(total_fail / max(n_iters, 1), 4),
        "live_vf_cex_frac": round(len(fail_rows) / max(n_iters, 1), 4),
    }
    if fail_rows:
        m = np.mean(fail_rows, axis=0)
        for i, name in enumerate(env_spec.PARAM_ORDER):
            out[f"cex_{name}"] = round(float(m[i]), 3)
    else:
        for name in env_spec.PARAM_ORDER:
            out[f"cex_{name}"] = 0.0
    return out


def run_one(job):
    arm, seed, total_steps = job
    torch.set_num_threads(1)
    env_spec = envs.get("cartpole")
    exam_sets = load_sets(envs.exam_dir("cartpole"))

    ss_env, ss_shuf, ss_samp, ss_troc = np.random.SeedSequence(seed).spawn(4)
    env_rng = np.random.default_rng(ss_env)
    shuf_rng = np.random.default_rng(ss_shuf)
    troc_rng = np.random.default_rng(ss_troc)
    torch.manual_seed(seed)
    samp_seed = int(ss_samp.generate_state(1)[0])
    random.seed(samp_seed)
    np.random.seed(samp_seed)

    unif_scen = load_scenic_verifai_sampler("random", env_spec.SCENIC_FILE)
    vf_scen = None
    if arm in ("ppo_verifai_ce", "troc_verifai_mix_ce"):
        vf_scen = load_scenic_verifai_sampler("ce", env_spec.SCENIC_FILE)
    elif arm == "troc_verifai_mix_mab":
        vf_scen = load_scenic_verifai_sampler("mab", env_spec.SCENIC_FILE)
    elif arm == "troc_verifai_halton":
        vf_scen = load_scenic_verifai_sampler("halton", env_spec.SCENIC_FILE)

    agent = Agent(env_spec.OBS_DIM, env_spec.ACTION_DIM)
    opt = optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)

    uses_troc = arm.startswith("troc_")
    num_steps = 1024
    n_iters = total_steps // num_steps
    gamma, gae_lam = 0.99, 0.95

    vf_feedback = None
    last_from_vf = False

    def next_task() -> tuple[dict, bool]:
        nonlocal vf_feedback
        if arm == "ppo_verifai_ce":
            t = draw_task(vf_scen, env_spec.PARAM_ORDER, feedback=vf_feedback)
            vf_feedback = None
            return t, True
        if arm == "troc_verifai_halton":
            return draw_task(vf_scen, env_spec.PARAM_ORDER), True
        if arm in ("troc_verifai_mix_ce", "troc_verifai_mix_mab") and troc_rng.random() < 0.30:
            t = draw_task(vf_scen, env_spec.PARAM_ORDER, feedback=vf_feedback)
            vf_feedback = None
            return t, True
        return draw_task(unif_scen, env_spec.PARAM_ORDER), False

    t0 = time.monotonic()
    params, last_from_vf = next_task()
    env = env_spec.make_env(params)
    obs, _ = env.reset(seed=int(env_rng.integers(1 << 30)))
    ep_obs, ep_act = [], []
    ep_steps = 0
    win_buf: list[tuple[np.ndarray, np.ndarray, float]] = []
    win_ema = 0.0
    troc_steps = 0

    for _it in range(n_iters):
        b_obs = torch.zeros((num_steps, env_spec.OBS_DIM))
        b_act = torch.zeros(num_steps, dtype=torch.long)
        b_lp = torch.zeros(num_steps)
        b_rew = torch.zeros(num_steps)
        b_done = torch.zeros(num_steps)
        b_val = torch.zeros(num_steps)

        for t in range(num_steps):
            obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act, lp, _, val = agent.get_action_and_value(obs_t)
            b_obs[t] = obs_t
            b_act[t] = act
            b_lp[t] = lp
            b_val[t] = val.flatten()
            ep_obs.append(np.asarray(obs, dtype=np.float32))
            ep_act.append(int(act.item()))

            next_obs, r, term, trunc, _ = env.step(int(act.item()))
            ep_steps += 1
            trunc = trunc or ep_steps >= env_spec.MAX_EPISODE_STEPS
            done = term or trunc
            b_rew[t] = float(r)
            b_done[t] = float(done)
            obs = next_obs

            if done:
                survived = 1.0 if (not term and ep_steps >= env_spec.MAX_EPISODE_STEPS) else 0.0
                win_ema = 0.97 * win_ema + 0.03 * survived
                if last_from_vf and arm in ("ppo_verifai_ce", "troc_verifai_mix_ce", "troc_verifai_mix_mab"):
                    # VerifAI counterexample feedback: failure -> rho = -0.5, survival -> rho = +0.5.
                    vf_feedback = survived - 0.5
                if uses_troc and survived > 0.5:
                    # Prioritize wins on harder physical corners (smaller force, larger init_range/masspole)
                    # and earlier wins when win_ema is still low.
                    hard_bonus = 1.0 + (1.0 - min(params["force_mag"], 16.0) / 16.0) + (params["init_range"] / 0.30)
                    pri = float(((1.0 - min(win_ema, 0.90)) ** 2 + 0.15) * hard_bonus)
                    win_buf.append((np.stack(ep_obs, axis=0), np.array(ep_act, dtype=np.int64), pri))
                    if len(win_buf) > 200:
                        win_buf.pop(0)
                ep_obs, ep_act = [], []
                ep_steps = 0
                params, last_from_vf = next_task()
                env = env_spec.make_env(params)
                obs, _ = env.reset(seed=int(env_rng.integers(1 << 30)))

        with torch.no_grad():
            nv = float(agent.get_value(torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)).item())
        adv = torch.zeros(num_steps)
        last = 0.0
        for t in reversed(range(num_steps)):
            nnt = 1.0 - b_done[t]
            nxt = nv if t == num_steps - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nxt * nnt - b_val[t]
            last = delta + gamma * gae_lam * nnt * last
            adv[t] = last
        ret_ = adv + b_val

        # Phase 1: Standard PPO update
        inds = np.arange(num_steps)
        mb_size = num_steps // 4
        for _ in range(4):
            shuf_rng.shuffle(inds)
            for s0 in range(0, num_steps, mb_size):
                mb = inds[s0 : s0 + mb_size]
                _, newlp, ent, newval = agent.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = (newlp - b_lp[mb]).exp()
                a_ = adv[mb]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * torch.clamp(ratio, 0.8, 1.2)).mean()
                vl = 0.5 * ((newval.view(-1) - ret_[mb]) ** 2).mean()
                loss = pg - 0.01 * ent.mean() + 0.5 * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()

        # Phase 2: Snapshot-KL-guarded discrete TROC consolidation
        if uses_troc and len(win_buf) >= 12:
            troc_steps += discrete_troc_consolidation(agent, opt, win_buf, troc_rng, n_steps=6, kl_cap=0.025)

    # Grade on official ACL27 frozen exam suites (random, adv, verifai)
    scores = {}
    for name in ("random", "adv", "verifai"):
        s = exam_sets[name]
        scores[f"exam_{name}"] = round(float(grade(env_spec, agent, s.params, s.s0)[0].mean()), 4)

    # Live VerifAI-CE adversarial falsification audit against this trained agent
    audit = live_verifai_falsification_audit(env_spec, agent, seed=seed, n_iters=80, starts_per_task=3)
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "env": "cartpole_scenic_verifai",
        "arm": arm,
        "seed": seed,
        "steps": total_steps,
        **scores,
        "exam_mean": round(float(np.mean(list(scores.values()))), 4),
        **audit,
        "troc_steps": troc_steps,
        "elapsed": elapsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104, 105, 106])
    ap.add_argument("--steps", type=int, default=204_800)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, args.steps) for seed in args.seeds for arm in args.arms]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            with args.out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(
                f"[{idx}/{len(jobs)}] {r['arm']:20s} s={r['seed']} "
                f"rand={r['exam_random']:.3f} adv={r['exam_adv']:.3f} vf_exam={r['exam_verifai']:.3f} "
                f"| live_vf_fail={r['live_vf_fail_rate']:.3f} (force={r['cex_force_mag']:.1f}, init={r['cex_init_range']:.2f}) ({r['elapsed']}s)",
                flush=True,
            )

    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
