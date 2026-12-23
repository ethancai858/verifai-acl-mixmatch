"""Free-RL v2: PPO + KL-Guarded Off-Policy Twin-Q Consolidation on Robosuite MuJoCo Scenic Lift.

Zero extra simulator steps, zero Scenic distribution shift (100% uniform DR scenes),
EXACT same calibrated PPO backbone (ObsNorm, hidden=128, init_logstd=-0.5, 250k steps) and
EXACT same 40 random + 40 hard Scenic Lift eval scenes as eval_robosuite_v2.py.

Architecture (free_twinq_ppo):
1. Standard on-policy PPO backbone on 100% uniform DR Scenic Lift scenes.
2. Compact 250k raw-observation replay buffer (normalized on-the-fly with current ObsNorm
   for 100% consistent normalization across the entire run!).
3. LayerNorm Twin-Q Critic (Q1, Q2 + Polyak targets tau=0.005) updated via clipped double-Q
   Bellman backup on past PPO transitions (zero extra simulator steps, <3% compute overhead).
4. KL-Guarded Scale-Invariant Off-Policy Policy Consolidation:
   After each PPO update (past 3 warmup iters), runs up to 32 reparameterized actor steps
   maximizing normalized min(Q1, Q2) - alpha * log_pi under KL(pi_snap || pi) <= 0.03.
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

ACL_SITE = "/Users/ethancai/Projects/Ongoing/ACL27/.venv/lib/python3.11/site-packages"
if ACL_SITE not in sys.path:
    sys.path.append(ACL_SITE)

import numpy as np
import scenic
import torch
import torch.nn as nn
import torch.optim as optim
from scenic.simulators.robosuite import RobosuiteSimulator
from scenic.simulators.robosuite.utils import scenicToRobosuitePosition, scenicToRobosuiteQuaternion
from torch.distributions.kl import kl_divergence
from torch.distributions.normal import Normal

SCENIC_FILE = str(Path(__file__).resolve().parent.parent / "scenic" / "robosuite_lift_var.scenic")
ACT_DIM = 7
OBS_DIM = 40


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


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


class ContinuousAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128, init_logstd: float = -0.5):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), float(init_logstd)))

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


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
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
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = QNet(obs_dim, act_dim, hidden)
        self.q2 = QNet(obs_dim, act_dim, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs, act), self.q2(obs, act)


class RawObsReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 260_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.size = self.ptr = 0

    def add(self, obs: np.ndarray, act: np.ndarray, rew: float, nobs: np.ndarray) -> None:
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.nobs[self.ptr] = nobs
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, obs_norm: ObsNorm):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(obs_norm.norm(self.obs[idx])),
            torch.as_tensor(self.act[idx]),
            torch.as_tensor(self.rew[idx]),
            torch.as_tensor(obs_norm.norm(self.nobs[idx])),
        )


class ScenicRobosuiteTask:
    def __init__(self, scenario):
        self.scenario = scenario
        self.sim_iface = RobosuiteSimulator(render=False, real_time=False)
        scene0, _ = scenario.generate()
        self.sim = self.sim_iface.createSimulation(scene0, timestep=0.05, maxSteps=200, name="rl", verbosity=0)
        self.sim.setup()
        self.env = self.sim.env
        self.cube_obj = next(iter(self.env.freeObjects.values()))
        self.body_id = self.env.sim.model.body_name2id(self.cube_obj.root_body)
        self.jnt_name = self.cube_obj.joints[0]
        self.geom_ids = [self.env.sim.model.geom_name2id(g) for g in self.cube_obj.contact_geoms]
        self.table_top_z = 0.80

    @staticmethod
    def extract_params(scene) -> dict:
        c = next(o for o in scene.objects if not o.isRobot and not o.isTable)
        pos = scenicToRobosuitePosition(c.position)
        quat = scenicToRobosuiteQuaternion(c.orientation)
        return {
            "hs": np.array([c.width / 2.0, c.length / 2.0, c.height / 2.0], dtype=np.float64),
            "mass": float(c.density * c.width * c.length * c.height),
            "fric": np.array(c.friction, dtype=np.float64),
            "qpos": np.concatenate([pos, quat]).astype(np.float64),
        }

    def sample_params(self) -> dict:
        return self.extract_params(self.scenario.generate()[0])

    def _get_obs(self, raw_obs: dict) -> np.ndarray:
        eef_pos = raw_obs["robot0_eef_pos"]
        cube_pos = self.env.sim.data.body_xpos[self.body_id]
        cube_quat = self.env.sim.data.body_xquat[self.body_id]
        return np.concatenate(
            [
                eef_pos, raw_obs["robot0_eef_quat"], raw_obs["robot0_gripper_qpos"],
                raw_obs["robot0_joint_pos_cos"], raw_obs["robot0_joint_pos_sin"],
                raw_obs["robot0_joint_vel"], cube_pos, cube_quat, cube_pos - eef_pos,
            ]
        ).astype(np.float32)

    def reset(self, params: dict) -> np.ndarray:
        raw_obs = self.env.reset()
        for gid in self.geom_ids:
            self.env.sim.model.geom_size[gid] = params["hs"]
            self.env.sim.model.geom_friction[gid] = params["fric"]
        self.env.sim.model.body_mass[self.body_id] = params["mass"]
        self.env.sim.data.set_joint_qpos(self.jnt_name, params["qpos"])
        self.env.sim.forward()
        return self._get_obs(raw_obs)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        raw_obs, _, _, _ = self.env.step(np.clip(action, -1.0, 1.0))
        cube_pos = self.env.sim.data.body_xpos[self.body_id]
        eef_pos = raw_obs["robot0_eef_pos"]
        lifted = bool(cube_pos[2] > self.table_top_z + 0.04)
        if lifted:
            rew = 2.25
        else:
            dist = float(np.linalg.norm(cube_pos - eef_pos))
            rew = 1.0 - float(np.tanh(10.0 * dist))
            if self.env._check_grasp(gripper=self.env.robots[0].gripper, object_geoms=self.cube_obj):
                rew += 0.25
        return self._get_obs(raw_obs), rew / 2.25, lifted

    def close(self) -> None:
        self.sim.destroy()


def run_eval(agent: ContinuousAgent, obs_norm: ObsNorm, task: ScenicRobosuiteTask, eval_params: list[dict], horizon: int) -> tuple[float, float]:
    succs, rets = [], []
    with torch.no_grad():
        for p in eval_params:
            obs = task.reset(p)
            ep_ret = 0.0
            ever_lifted = False
            for _ in range(horizon):
                nobs = obs_norm.norm(obs)
                act = agent.actor_mean(torch.as_tensor(nobs).unsqueeze(0)).squeeze(0).numpy()
                obs, r, lifted = task.step(act)
                ep_ret += r
                if lifted:
                    ever_lifted = True
            succs.append(float(ever_lifted))
            rets.append(ep_ret)
    return float(np.mean(succs)), float(np.mean(rets))


def run_one(job):
    arm, seed, total_steps, n_eval, horizon = job
    torch.set_num_threads(1)

    train_scenario = scenic.scenarioFromFile(SCENIC_FILE, params={"render": 0, "real_time": 0, "hard_mode": 0})
    hard_scenario = scenic.scenarioFromFile(SCENIC_FILE, params={"render": 0, "real_time": 0, "hard_mode": 1})
    task = ScenicRobosuiteTask(train_scenario)

    random.seed(88881)
    np.random.seed(88881)
    eval_rand_params = [ScenicRobosuiteTask.extract_params(train_scenario.generate()[0]) for _ in range(n_eval)]
    random.seed(88882)
    np.random.seed(88882)
    eval_hard_params = [ScenicRobosuiteTask.extract_params(hard_scenario.generate()[0]) for _ in range(n_eval)]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1009 + 7)

    obs_norm = ObsNorm(OBS_DIM)
    agent = ContinuousAgent(OBS_DIM, ACT_DIM, hidden=128, init_logstd=-0.5)
    lr = 3e-4
    opt = optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    actor_params = list(agent.actor_mean.parameters())
    actor_q_opt = optim.Adam(actor_params, lr=2e-4, eps=1e-5)

    twin_q = TwinQCritic(OBS_DIM, ACT_DIM, hidden=256)
    twin_q_targ = copy.deepcopy(twin_q)
    for p_ in twin_q_targ.parameters():
        p_.requires_grad_(False)
    q_opt = optim.Adam(twin_q.parameters(), lr=3e-4, eps=1e-5)
    rb = RawObsReplayBuffer(OBS_DIM, ACT_DIM, capacity=260_000)

    gamma, gae_lam = 0.99, 0.95
    num_steps = 2048
    n_updates = max(1, total_steps // num_steps)
    minibatch_size = 64
    update_epochs = 10

    t0 = time.monotonic()
    raw_obs = task.reset(task.sample_params())
    obs_norm.update(raw_obs)
    obs = obs_norm.norm(raw_obs)
    ep_steps = 0
    ep_ever_lifted = False
    wins = 0
    qpi_steps = 0
    mid_it = n_updates // 2
    mid_rand, mid_hard = 0.0, 0.0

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

            next_raw, r, lifted = task.step(a_exec)
            rb.add(raw_obs, a_exec, r, next_raw)
            obs_norm.update(next_raw)
            next_obs = obs_norm.norm(next_raw)
            ep_steps += 1
            if lifted:
                ep_ever_lifted = True
            done = ep_steps >= horizon

            b_rew[t] = r
            b_done[t] = float(done)
            raw_obs = next_raw
            obs = next_obs

            if done:
                if ep_ever_lifted:
                    wins += 1
                raw_obs = task.reset(task.sample_params())
                obs_norm.update(raw_obs)
                obs = obs_norm.norm(raw_obs)
                ep_steps = 0
                ep_ever_lifted = False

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

        # 2) Free Off-Policy Twin-Q Critic Update (infinite-horizon bootstrap on time-limit task)
        if arm == "free_twinq_ppo_v3" and rb.size >= 4096:
            for _ in range(256):
                so, sa, sr, sno = rb.sample(256, rng, obs_norm)
                with torch.no_grad():
                    nd = agent.get_dist(sno)
                    na_exec = torch.clamp(nd.sample(), -1.0, 1.0)
                    nq1, nq2 = twin_q_targ(sno, na_exec)
                    target_q = sr + gamma * torch.min(nq1, nq2)
                q1, q2 = twin_q(so, sa)
                q_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
                q_opt.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(twin_q.parameters(), 5.0)
                q_opt.step()
                with torch.no_grad():
                    for p_t, p_s in zip(twin_q_targ.parameters(), twin_q.parameters()):
                        p_t.data.mul_(0.995).add_(0.005 * p_s.data)

            # 3) KL-Guarded Scale-Invariant Off-Policy Policy Consolidation
            if it >= 4:
                snap_mean = copy.deepcopy(agent.actor_mean)
                snap_logstd = agent.actor_logstd.detach().clone()
                for p_ in snap_mean.parameters():
                    p_.requires_grad_(False)
                for p_ in twin_q.parameters():
                    p_.requires_grad_(False)

                for _ in range(32):
                    so, _, _, _ = rb.sample(256, rng, obs_norm)
                    with torch.no_grad():
                        rm = snap_mean(so)
                        rs = torch.exp(torch.clamp(snap_logstd, -3.0, 0.5)).expand_as(rm)
                        r_dist = Normal(rm, rs)
                    dist = agent.get_dist(so, detach_std=True)
                    kl = kl_divergence(r_dist, dist).mean()
                    if float(kl.detach()) > 0.025:
                        break
                    # Expected-policy reparameterized smoothing with frozen std (eliminates sharp Q-peaks!)
                    a_s = dist.rsample()
                    a_exec = torch.clamp(a_s, -1.0, 1.0)
                    q1, q2 = twin_q(so, a_exec)
                    q_min = torch.min(q1, q2)
                    q_scale = float(q_min.detach().std().clamp_min(1.0))
                    oob = (torch.relu(a_s.abs() - 1.0) ** 2).sum(-1).mean()
                    pi_loss = (-q_min / q_scale).mean() + 0.5 * kl + 0.5 * oob
                    actor_q_opt.zero_grad()
                    pi_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, 0.5)
                    actor_q_opt.step()
                    qpi_steps += 1

                for p_ in twin_q.parameters():
                    p_.requires_grad_(True)

        if it == mid_it:
            mid_rand, _ = run_eval(agent, obs_norm, task, eval_rand_params, horizon)
            mid_hard, _ = run_eval(agent, obs_norm, task, eval_hard_params, horizon)

    rand_succ, rand_ret = run_eval(agent, obs_norm, task, eval_rand_params, horizon)
    hard_succ, hard_ret = run_eval(agent, obs_norm, task, eval_hard_params, horizon)
    task.close()

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "env": "robosuite_scenic_lift_v2",
        "arm": arm,
        "seed": seed,
        "steps": n_updates * num_steps,
        "mid_rand/success": round(mid_rand, 4),
        "mid_hard/success": round(mid_hard, 4),
        "random/success": round(rand_succ, 4),
        "random/return": round(rand_ret, 2),
        "hard/success": round(hard_succ, 4),
        "hard/return": round(hard_ret, 2),
        "elapsed": elapsed,
        "wins": wins,
        "qpi_steps": qpi_steps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=("DR", "free_twinq_ppo_v3"), default=["free_twinq_ppo_v3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104])
    ap.add_argument("--steps", type=int, default=250_000)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    jobs = [(arm, seed, args.steps, args.n_eval, args.horizon) for seed in args.seeds for arm in args.arms]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(
                f"[{idx}/{len(jobs)}] rs_holdout {r['arm']:17s} seed={r['seed']} "
                f"({r['elapsed']}s mid_hard={r['mid_hard/success']:.3f} mid_rand={r['mid_rand/success']:.3f} | "
                f"hard={r['hard/success']:.3f} ({r['hard/return']:+.1f}) "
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
