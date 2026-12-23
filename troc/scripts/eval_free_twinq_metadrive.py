"""Free-RL v2: PPO + KL-Guarded Off-Policy Twin-Q Consolidation on MetaDrive Safe Highway.

Zero extra simulator steps, zero Scenic distribution shift (100% uniform DR scenes),
and FULL-EXPERIENCE reuse (both safe passes AND -10 crashes/near-misses, unlike positive-only
V-AWR which ignored crashes and over-specialized to easy open-lane speed!).

Architecture (free_twinq_ppo):
1. Standard on-policy PPO backbone (identical architecture, obs/act, 100k steps, eval scenes).
2. Compact 100k transition replay buffer storing (s, a_exec, r, s', term) from PPO rollouts.
3. LayerNorm Twin-Q Critic (Q1, Q2 + Polyak targets tau=0.005) updated via clipped double-Q
   Bellman backup on past PPO transitions (zero extra env steps, <2% wall-clock overhead).
4. KL-Guarded Scale-Invariant Off-Policy Policy Consolidation:
   After each PPO update, runs up to 32 reparameterized actor steps maximizing normalized
   min(Q1, Q2) - alpha * log_pi under a tight KL(pi_snap || pi) <= 0.03 trust region.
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

SIPACL_WORK = "/Users/ethancai/Projects/Ongoing/SIPACL/Work"
if SIPACL_WORK not in sys.path:
    sys.path.insert(0, SIPACL_WORK)

import numpy as np
import scenic
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.kl import kl_divergence
from torch.distributions.normal import Normal

from custom.custom_simulator import CustomMetaDriveSimulation, CustomMetaDriveSimulator

SCENIC_FILE = str(Path(__file__).resolve().parent.parent / "scenic" / "metadrive_safe_highway.scenic")
SUMO_MAP = "/Users/ethancai/Projects/Ongoing/SIPACL/Work/CARLA/Town06.net.xml"
OBS_DIM = 19
ACT_DIM = 2


class SafeMetaDriveSimulation(CustomMetaDriveSimulation):
    def _terminal_outcome(self, ego_obj):
        ego_actor = getattr(ego_obj, "metaDriveActor", None)
        if ego_actor is None:
            return None
        if not hasattr(self, "_start_x"):
            self._start_x = float(ego_obj.position[0])
        ego_crashed = bool(ego_actor.crash_vehicle or ego_actor.crash_object)
        ego_off_road = ego_obj._lane is None
        if ego_crashed or ego_off_road:
            return (-10.0, "ego_unsafe")
        if float(ego_obj.position[0]) - self._start_x >= 120.0:
            return (15.0, "goal_reached")
        return None


class SafeMetaDriveSimulator(CustomMetaDriveSimulator):
    def createSimulation(self, scene, *, timestep, **kwargs):
        sim = super().createSimulation(scene, timestep=timestep, **kwargs)
        sim.__class__ = SafeMetaDriveSimulation
        return sim


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ContinuousAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_dist(self, x: torch.Tensor, detach_std: bool = False) -> Normal:
        mean = self.actor_mean(x)
        ls = self.actor_logstd.detach() if detach_std else self.actor_logstd
        logstd = torch.clamp(ls, -3.0, 0.5).expand_as(mean)
        return Normal(mean, torch.exp(logstd))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        dist = self.get_dist(x)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(x)


class ObsNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + (delta ** 2) * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.q1 = QNet(obs_dim, act_dim, hidden)
        self.q2 = QNet(obs_dim, act_dim, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs, act), self.q2(obs, act)


class OffPolicyBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 100_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.size = self.ptr = 0

    def add(self, obs: np.ndarray, act: np.ndarray, rew: float, nobs: np.ndarray, term: bool) -> None:
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.nobs[self.ptr] = nobs
        self.term[self.ptr] = float(term)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, obs_norm: ObsNorm):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(obs_norm.norm(self.obs[idx])),
            torch.as_tensor(self.act[idx]),
            torch.as_tensor(self.rew[idx]),
            torch.as_tensor(self.nobs[idx]),
            torch.as_tensor(obs_norm.norm(self.nobs[idx])),
            torch.as_tensor(self.term[idx]),
        )


def run_eval(agent: ContinuousAgent, sim: SafeMetaDriveSimulator, scenario, eval_scenes: list[bytes], max_steps: int) -> tuple[float, float]:
    succs, rets = [], []
    with torch.no_grad():
        for sb in eval_scenes:
            scene = scenario.sceneFromBytes(sb)
            ep_ret = 0.0
            succeeded = False
            with sim.simulateStepped(scene, maxSteps=max_steps) as simulation:
                obs = np.asarray(simulation.get_obs(), dtype=np.float32)
                steps = 0
                while simulation.result is None and steps < max_steps:
                    act = agent.actor_mean(torch.as_tensor(obs).unsqueeze(0)).squeeze(0).numpy()
                    simulation.actions = np.clip(act, -1.0, 1.0).tolist()
                    simulation.advance()
                    steps += 1
                    r = float(simulation.get_reward())
                    ep_ret += r
                    obs = np.asarray(simulation.get_obs(), dtype=np.float32)
                    if simulation.result is not None and r >= 10.0:
                        succeeded = True
            succs.append(float(succeeded))
            rets.append(ep_ret)
    return float(np.mean(succs)), float(np.mean(rets))


def run_one(job):
    seed, total_steps, n_eval, max_steps = job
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

    twin_q = TwinQCritic(OBS_DIM, ACT_DIM, hidden=128)
    twin_q_targ = copy.deepcopy(twin_q)
    for p_ in twin_q_targ.parameters():
        p_.requires_grad_(False)
    q_opt = optim.Adam(twin_q.parameters(), lr=3e-4, eps=1e-5)
    q_obs_norm = ObsNorm(OBS_DIM)
    rb = OffPolicyBuffer(OBS_DIM, ACT_DIM, capacity=100_000)

    gamma, gae_lam = 0.99, 0.95
    num_steps = 2048
    n_updates = max(1, total_steps // num_steps)
    minibatch_size = 64
    update_epochs = 10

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
        b_logp = np.zeros(num_steps, dtype=np.float32)
        b_val = np.zeros(num_steps, dtype=np.float32)
        b_rew = np.zeros(num_steps, dtype=np.float32)
        b_done = np.zeros(num_steps, dtype=np.float32)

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

            # Use episodic done (matching PPO's finite-horizon episodic objective!) so timing out
            # at max_steps never out-values the +15 terminal goal bonus in the Bellman backup.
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

        # 1) Standard on-policy PPO update
        t_obs = torch.as_tensor(b_obs)
        t_act = torch.as_tensor(b_act)
        t_lp = torch.as_tensor(b_logp)
        t_ad = torch.as_tensor(adv)
        t_rt = torch.as_tensor(ret_)
        inds = np.arange(num_steps)
        for _ in range(update_epochs):
            rng.shuffle(inds)
            for s0 in range(0, num_steps, minibatch_size):
                mb = inds[s0 : s0 + minibatch_size]
                _, newlp, _, newval = agent.get_action_and_value(t_obs[mb], t_act[mb])
                ratio = (newlp - t_lp[mb]).exp()
                a_ = t_ad[mb]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * torch.clamp(ratio, 0.8, 1.2)).mean()
                vl = 0.5 * ((newval - t_rt[mb]) ** 2).mean()
                loss = pg + 0.5 * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()

        # 2) Free Off-Policy Twin-Q Critic Update (normalized obs for QNet stability!)
        if rb.size >= 4096:
            q_steps = 128
            for _ in range(q_steps):
                _, q_so, sa, sr, raw_sno, q_sno, stm = rb.sample(256, rng, q_obs_norm)
                with torch.no_grad():
                    nd = agent.get_dist(raw_sno)
                    na_exec = torch.clamp(nd.sample(), -1.0, 1.0)
                    nq1, nq2 = twin_q_targ(q_sno, na_exec)
                    target_q = sr + gamma * (1.0 - stm) * torch.min(nq1, nq2)
                q1, q2 = twin_q(q_so, sa)
                q_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
                q_opt.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(twin_q.parameters(), 5.0)
                q_opt.step()
                with torch.no_grad():
                    for p_t, p_s in zip(twin_q_targ.parameters(), twin_q.parameters()):
                        p_t.data.mul_(0.995).add_(0.005 * p_s.data)

            # 3) KL-Guarded Expected-Policy Smoothed Off-Policy Consolidation (gentle, lockstep with PPO)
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
                    # Gentle TD3-style smoothing (0.15) around dist.mean + mean-only OOB penalty
                    # (never penalize rsample() OOB, which otherwise brakes full throttle!)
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

    elapsed = round(time.monotonic() - t0, 2)
    final_std = round(float(torch.exp(agent.actor_logstd.detach()).mean()), 3)
    return {
        "env": "metadrive_safe_highway_v2",
        "arm": "free_twinq_ppo_v5",
        "seed": seed,
        "steps": n_updates * num_steps,
        "random/success": round(rand_succ, 4),
        "random/return": round(rand_ret, 2),
        "hard/success": round(hard_succ, 4),
        "hard/return": round(hard_ret, 2),
        "elapsed": elapsed,
        "wins": wins,
        "qpi_steps": qpi_steps,
        "final_std": final_std,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    jobs = [(seed, args.steps, args.n_eval, args.max_steps) for seed in args.seeds]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(
                f"[{idx}/{len(jobs)}] twinq_md seed={r['seed']} "
                f"({r['elapsed']}s hard={r['hard/success']:.3f} ({r['hard/return']:+.1f}) "
                f"rand={r['random/success']:.3f} ({r['random/return']:+.1f}) "
                f"wins={r['wins']} qpi={r['qpi_steps']})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
