"""Conservative / In-Support TROC-Q (IQL-AWAC & CQL) on MetaDrive Safe Highway.

Tests whether eliminating out-of-distribution Q-extrapolation across MetaDrive's abrupt
-10 crash / +15 goal reward cliffs conquers our ONLY documented failure mode across all 9 domains
(where DR = 0.525 hard / 0.900 random beat plain TROC-Q = 0.275-0.425 hard).

Arms (100k steps, exact same 40 random + 40 hard Scenic eval scenes as eval_free_twinq_metadrive.py):
  1. troc_q_iql_awac : 100% in-support Implicit Expectile-V (tau=0.70) + Twin-Q + Advantage-Weighted
                       Snapshot-KL Actor Consolidation (NEVER queries OOD actions in Bellman backup
                       or actor update; frozen actor_logstd; Gaussian KL <= 0.015).
  2. troc_q_cql      : CQL-regularized Twin-Q (penalizing OOD uniform actions in Q) + gentle smoothed
                       mean-only actor consolidation under Gaussian KL <= 0.015.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ACL_SITE = "/Users/ethancai/Projects/Ongoing/ACL27/.venv/lib/python3.11/site-packages"
if ACL_SITE not in sys.path:
    sys.path.append(ACL_SITE)

import numpy as np
import scenic
import torch
from torch import nn, optim
from torch.distributions.kl import kl_divergence
from torch.distributions.normal import Normal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_free_twinq_metadrive import (
    ACT_DIM,
    OBS_DIM,
    SCENIC_FILE,
    SIPACL_WORK,
    SUMO_MAP,
    ContinuousAgent,
    ObsNorm,
    OffPolicyBuffer,
    SafeMetaDriveSimulator,
    TwinQCritic,
    run_eval,
)

ARMS = ("troc_q_iql_awac", "troc_q_cql")


class ExpectileVNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def expectile_loss(diff: torch.Tensor, tau: float = 0.70) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return (weight * (diff ** 2)).mean()


def run_one(job):
    arm, seed, total_steps, n_eval, max_steps = job
    os.chdir(SIPACL_WORK)
    torch.set_num_threads(1)

    train_scenario = scenic.scenarioFromFile(SCENIC_FILE, mode2D=True, params={"render": 0, "hard_mode": 0})
    hard_scenario = scenic.scenarioFromFile(SCENIC_FILE, mode2D=True, params={"render": 0, "hard_mode": 1})
    sim = SafeMetaDriveSimulator(timestep=0.1, render=False, sumo_map=SUMO_MAP, max_steps=max_steps)

    random.seed(99991)
    np.random.seed(99991)
    eval_rand_scenes = [train_scenario.sceneToBytes(train_scenario.generate()[0]) for _ in range(n_eval)]
    random.seed(99992)
    np.random.seed(99992)
    eval_hard_scenes = [hard_scenario.sceneToBytes(hard_scenario.generate()[0]) for _ in range(n_eval)]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1009 + 7)

    agent = ContinuousAgent(OBS_DIM, ACT_DIM)
    lr = 3e-4
    opt = optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    actor_params = list(agent.actor_mean.parameters())
    actor_q_opt = optim.Adam(actor_params, lr=2e-4, eps=1e-5)

    q_obs_norm = ObsNorm(OBS_DIM)
    twin_q = TwinQCritic(OBS_DIM, ACT_DIM, hidden=256)
    twin_q_targ = copy.deepcopy(twin_q)
    for p_ in twin_q_targ.parameters():
        p_.requires_grad_(False)
    q_opt = optim.Adam(twin_q.parameters(), lr=3e-4, eps=1e-5)

    v_net = ExpectileVNet(OBS_DIM, hidden=256)
    v_opt = optim.Adam(v_net.parameters(), lr=3e-4, eps=1e-5)

    rb = OffPolicyBuffer(OBS_DIM, ACT_DIM, capacity=100_000)

    gamma, gae_lam = 0.99, 0.95
    num_steps = 2048
    n_updates = max(1, total_steps // num_steps)

    t0 = time.monotonic()
    sim_ctx = sim.simulateStepped(train_scenario.generate()[0], maxSteps=max_steps)
    simulation = sim_ctx.__enter__()
    obs = np.asarray(simulation.get_obs(), dtype=np.float32)
    ep_steps = 0
    wins = 0
    qpi_steps = 0

    for it in range(1, n_updates + 1):
        frac = 1.0 - (it - 1.0) / n_updates
        opt.param_groups[0]["lr"] = frac * lr
        actor_q_opt.param_groups[0]["lr"] = max(0.2, frac) * 2e-4

        b_obs = np.zeros((num_steps, OBS_DIM), dtype=np.float32)
        b_act = np.zeros((num_steps, ACT_DIM), dtype=np.float32)
        b_logp = np.zeros((num_steps, ), dtype=np.float32)
        b_val = np.zeros((num_steps, ), dtype=np.float32)
        b_rew = np.zeros((num_steps, ), dtype=np.float32)
        b_done = np.zeros((num_steps, ), dtype=np.float32)

        for t in range(num_steps):
            b_obs[t] = obs
            with torch.no_grad():
                a_t, lp_t, _, v_t = agent.get_action_and_value(torch.as_tensor(obs).unsqueeze(0))
            a_np = a_t.squeeze(0).numpy()
            a_exec = np.clip(a_np, -1.0, 1.0)
            b_act[t], b_logp[t], b_val[t] = a_np, float(lp_t.item()), float(v_t.item())

            simulation.actions = a_exec.tolist()
            simulation.advance()
            ep_steps += 1
            r = float(simulation.get_reward())
            next_obs = np.asarray(simulation.get_obs(), dtype=np.float32)
            term = simulation.result is not None
            trunc = (not term) and (ep_steps >= max_steps)
            done = term or trunc

            rb.add(obs, a_exec, r, next_obs, done)
            q_obs_norm.update(obs)
            b_rew[t] = r
            b_done[t] = float(done)
            obs = next_obs

            if done:
                if term and r >= 10.0:
                    wins += 1
                sim_ctx.__exit__(None, None, None)
                sim_ctx = sim.simulateStepped(train_scenario.generate()[0], maxSteps=max_steps)
                simulation = sim_ctx.__enter__()
                obs = np.asarray(simulation.get_obs(), dtype=np.float32)
                ep_steps = 0

        with torch.no_grad():
            nv = float(agent.get_value(torch.as_tensor(obs).unsqueeze(0)).item())
        adv = np.zeros(num_steps, dtype=np.float32)
        last = 0.0
        for t in reversed(range(num_steps)):
            nnt = 1.0 - b_done[t]
            nxt = nv if t == num_steps - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nxt * nnt - b_val[t]
            last = delta + gamma * gae_lam * nnt * last
            adv[t] = last
        ret_ = adv + b_val

        # Phase 1: Standard on-policy PPO anchor
        t_obs, t_act, t_lp = torch.as_tensor(b_obs), torch.as_tensor(b_act), torch.as_tensor(b_logp)
        t_ad, t_rt = torch.as_tensor(adv), torch.as_tensor(ret_)
        inds = np.arange(num_steps)
        for _ in range(10):
            rng.shuffle(inds)
            for s0 in range(0, num_steps, 64):
                mb = inds[s0 : s0 + 64]
                _, newlp, _, newval = agent.get_action_and_value(t_obs[mb], t_act[mb])
                ratio = (newlp - t_lp[mb]).exp()
                a_ = t_ad[mb]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * torch.clamp(ratio, 0.8, 1.2)).mean()
                vl = 0.5 * ((newval - t_rt[mb]) ** 2).mean()
                opt.zero_grad()
                (pg + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()

        # Phase 2: Conservative / In-Support Off-Policy Consolidation
        if rb.size >= 4096:
            if arm == "troc_q_iql_awac":
                # 100% in-support IQL critic updates (never queries OOD actions!)
                for _ in range(128):
                    _, q_so, sa, sr, _, q_sno, stm = rb.sample(256, rng, q_obs_norm)
                    with torch.no_grad():
                        tq1, tq2 = twin_q_targ(q_so, sa)
                        tq_min = torch.min(tq1, tq2)
                    v_loss = expectile_loss(tq_min - v_net(q_so), tau=0.70)
                    v_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(v_net.parameters(), 5.0)
                    v_opt.step()

                    with torch.no_grad():
                        next_v = v_net(q_sno)
                        target_q = sr + gamma * (1.0 - stm) * next_v
                    q1, q2 = twin_q(q_so, sa)
                    q_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
                    q_opt.zero_grad()
                    q_loss.backward()
                    nn.utils.clip_grad_norm_(twin_q.parameters(), 5.0)
                    q_opt.step()
                    with torch.no_grad():
                        for p_t, p_s in zip(twin_q_targ.parameters(), twin_q.parameters()):
                            p_t.data.mul_(0.995).add_(0.005 * p_s.data)

                if it >= 4:
                    snap_mean = copy.deepcopy(agent.actor_mean)
                    snap_logstd = agent.actor_logstd.detach().clone()
                    for p_ in snap_mean.parameters():
                        p_.requires_grad_(False)
                    for _ in range(16):
                        raw_so, q_so, sa, _, _, _, _ = rb.sample(256, rng, q_obs_norm)
                        with torch.no_grad():
                            rm = snap_mean(raw_so)
                            rs = torch.exp(torch.clamp(snap_logstd, -3.0, 0.5)).expand_as(rm)
                            r_dist = Normal(rm, rs)
                            q1, q2 = twin_q(q_so, sa)
                            a_iql = torch.min(q1, q2) - v_net(q_so)
                            a_norm = (a_iql - a_iql.mean()) / (a_iql.std().clamp_min(1.0))
                            # Strict positive-advantage weighting on real in-support actions
                            aw = torch.where(a_norm > 0.0, torch.exp(torch.clamp(1.5 * a_norm, max=3.0)), torch.zeros_like(a_norm))
                            if float(aw.sum()) < 1e-4:
                                continue
                            aw = aw / aw.mean().clamp_min(1e-4)
                        dist = agent.get_dist(raw_so, detach_std=True)
                        kl = kl_divergence(r_dist, dist).mean()
                        if float(kl.detach()) > 0.015:
                            break
                        lp = dist.log_prob(sa).sum(-1)
                        pi_loss = -(aw * lp).mean() + 0.5 * kl
                        actor_q_opt.zero_grad()
                        pi_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 0.5)
                        actor_q_opt.step()
                        qpi_steps += 1

            elif arm == "troc_q_cql":
                # CQL-regularized LayerNorm Twin-Q (pushes OOD actions down)
                for _ in range(128):
                    _, q_so, sa, sr, raw_sno, q_sno, stm = rb.sample(256, rng, q_obs_norm)
                    with torch.no_grad():
                        nd = agent.get_dist(raw_sno)
                        na_exec = torch.clamp(nd.sample(), -1.0, 1.0)
                        nq1, nq2 = twin_q_targ(q_sno, na_exec)
                        target_q = sr + gamma * (1.0 - stm) * torch.min(nq1, nq2)
                    q1, q2 = twin_q(q_so, sa)
                    bellman = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
                    # CQL conservative penalty over 4 random OOD actions per state
                    bsz = q_so.shape[0]
                    rand_a = torch.empty((bsz * 4, ACT_DIM)).uniform_(-1.0, 1.0)
                    q_so_rep = q_so.unsqueeze(1).expand(-1, 4, -1).reshape(bsz * 4, OBS_DIM)
                    rq1, rq2 = twin_q(q_so_rep, rand_a)
                    cql1 = torch.logsumexp(rq1.view(bsz, 4), dim=1).mean() - q1.mean()
                    cql2 = torch.logsumexp(rq2.view(bsz, 4), dim=1).mean() - q2.mean()
                    q_loss = bellman + 0.5 * (cql1 + cql2)
                    q_opt.zero_grad()
                    q_loss.backward()
                    nn.utils.clip_grad_norm_(twin_q.parameters(), 5.0)
                    q_opt.step()
                    with torch.no_grad():
                        for p_t, p_s in zip(twin_q_targ.parameters(), twin_q.parameters()):
                            p_t.data.mul_(0.995).add_(0.005 * p_s.data)

                if it >= 6:
                    snap_mean = copy.deepcopy(agent.actor_mean)
                    snap_logstd = agent.actor_logstd.detach().clone()
                    for p_ in snap_mean.parameters():
                        p_.requires_grad_(False)
                    for p_ in twin_q.parameters():
                        p_.requires_grad_(False)
                    for _ in range(16):
                        raw_so, q_so, _, _, _, _, _ = rb.sample(256, rng, q_obs_norm)
                        with torch.no_grad():
                            rm = snap_mean(raw_so)
                            rs = torch.exp(torch.clamp(snap_logstd, -3.0, 0.5)).expand_as(rm)
                            r_dist = Normal(rm, rs)
                        dist = agent.get_dist(raw_so, detach_std=True)
                        kl = kl_divergence(r_dist, dist).mean()
                        if float(kl.detach()) > 0.015:
                            break
                        noise = torch.clamp(0.15 * torch.randn_like(dist.mean), -0.3, 0.3)
                        a_exec = torch.clamp(dist.mean + noise, -1.0, 1.0)
                        q1, q2 = twin_q(q_so, a_exec)
                        q_min = torch.min(q1, q2)
                        q_scale = float(q_min.detach().std().clamp_min(1.0))
                        oob = (torch.relu(dist.mean.abs() - 1.0) ** 2).sum(-1).mean()
                        pi_loss = (-q_min / q_scale).mean() + 0.6 * kl + 0.2 * oob
                        actor_q_opt.zero_grad()
                        pi_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 0.5)
                        actor_q_opt.step()
                        qpi_steps += 1
                    for p_ in twin_q.parameters():
                        p_.requires_grad_(True)

    sim_ctx.__exit__(None, None, None)
    rand_succ, rand_ret = run_eval(agent, sim, train_scenario, eval_rand_scenes, max_steps)
    hard_succ, hard_ret = run_eval(agent, sim, hard_scenario, eval_hard_scenes, max_steps)
    sim.destroy()

    return {
        "env": "metadrive_safe_highway_v2",
        "arm": arm,
        "seed": seed,
        "steps": n_updates * num_steps,
        "random/success": round(rand_succ, 4),
        "random/return": round(rand_ret, 2),
        "hard/success": round(hard_succ, 4),
        "hard/return": round(hard_ret, 2),
        "wins": wins,
        "qpi_steps": qpi_steps,
        "elapsed": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["troc_q_iql_awac"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, args.steps, args.n_eval, args.max_steps) for seed in args.seeds for arm in args.arms]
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
                f"[{idx}/{len(jobs)}] {r['arm']:17s} s={r['seed']} "
                f"rand={r['random/success']:.3f} ({r['random/return']:+.1f}) "
                f"hard={r['hard/success']:.3f} ({r['hard/return']:+.1f}) ({r['elapsed']}s)",
                flush=True,
            )
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
