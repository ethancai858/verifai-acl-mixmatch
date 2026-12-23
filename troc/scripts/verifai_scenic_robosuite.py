"""Scenic + VerifAI x TROC-Q on Robosuite MuJoCo Lift (Ethan's Scenic PR).

Integrates native Scenic VerifaiRange parameters (`troc/scenic/robosuite_lift_verifai.scenic`)
with VerifAI samplers (`random`, `halton`, `ce`) and TROC-Q (`free_twinq_ppo_v3`), plus a
post-training live VerifAI-CE adversarial falsification audit over the 6D physical parameter space.

Run with Ethan's Scenic venv (which has both Scenic Robosuite PR and VerifAI installed):
  /Users/ethancai/Projects/Ongoing/Scenic/.venv/bin/python troc/scripts/verifai_scenic_robosuite.py \
      --arms troc_q_uniform troc_q_verifai_halton troc_q_verifai_mix_ce \
      --seeds 301 302 303 304 --steps 250000 --workers 4 \
      --out troc/results/results_robosuite_verifai_250k.csv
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
from dotmap import DotMap
from torch import nn, optim
from torch.distributions.kl import kl_divergence
from torch.distributions.normal import Normal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_free_twinq_robosuite import (
    ACT_DIM,
    OBS_DIM,
    ContinuousAgent,
    ObsNorm,
    RawObsReplayBuffer,
    ScenicRobosuiteTask,
    TwinQCritic,
    run_eval,
)

SCENIC_DIR = SCRIPT_DIR.parent / "scenic"
VERIFAI_SCENIC_FILE = str(SCENIC_DIR / "robosuite_lift_verifai.scenic")
STD_SCENIC_FILE = str(SCENIC_DIR / "robosuite_lift_var.scenic")

ARMS = ("DR", "troc_q_uniform", "troc_q_verifai_halton", "troc_q_verifai_mix_ce")


def load_verifai_robosuite_scenario(kind: str):
    base = {"render": 0, "real_time": 0, "verifaiSamplerType": kind}
    if kind == "ce":
        base["verifaiSamplerParams"] = DotMap(
            alpha=0.9,
            thres=0.0,
            cont=DotMap(buckets=4, dist=None),
            disc=DotMap(dist=None),
        )
    return scenic.scenarioFromFile(VERIFAI_SCENIC_FILE, params=base)


def run_live_verifai_falsification(
    agent: ContinuousAgent,
    obs_norm: ObsNorm,
    task: ScenicRobosuiteTask,
    horizon: int,
    seed: int,
    n_iters: int = 40,
) -> dict[str, float]:
    """Point a fresh VerifAI-CE falsifier at the trained policy over 6D Scenic physical parameters."""
    random.seed(seed * 911 + 5)
    np.random.seed(seed * 911 + 5)
    ce_scen = load_verifai_robosuite_scenario("ce")
    feedback = None
    fails = 0
    fail_rows = []
    with torch.no_grad():
        for _ in range(n_iters):
            scene, _ = ce_scen.generate(feedback=feedback)
            p = ScenicRobosuiteTask.extract_params(scene)
            obs = task.reset(p)
            ever_lifted = False
            for _ in range(horizon):
                nobs = obs_norm.norm(obs)
                act = agent.actor_mean(torch.as_tensor(nobs).unsqueeze(0)).squeeze(0).numpy()
                obs, _, lifted = task.step(act)
                if lifted:
                    ever_lifted = True
            feedback = 0.5 if ever_lifted else -0.5
            if not ever_lifted:
                fails += 1
                fail_rows.append(
                    [
                        float(scene.params["cubeSize"]),
                        float(np.hypot(scene.params["cubeX"], scene.params["cubeY"])),
                        float(scene.params["cubeDens"]),
                        float(scene.params["cubeFric"]),
                    ]
                )
    out = {"live_vf_fail_rate": round(fails / max(n_iters, 1), 4)}
    if fail_rows:
        m = np.mean(fail_rows, axis=0)
        out["cex_size"] = round(float(m[0]), 4)
        out["cex_radius"] = round(float(m[1]), 4)
        out["cex_dens"] = round(float(m[2]), 1)
        out["cex_fric"] = round(float(m[3]), 3)
    else:
        out["cex_size"] = 0.0
        out["cex_radius"] = 0.0
        out["cex_dens"] = 0.0
        out["cex_fric"] = 0.0
    return out


def run_one(job):
    arm, seed, total_steps, n_eval, horizon, audit_iters = job
    torch.set_num_threads(1)

    unif_scen = load_verifai_robosuite_scenario("random")
    hard_scen = scenic.scenarioFromFile(STD_SCENIC_FILE, params={"render": 0, "real_time": 0, "hard_mode": 1})
    vf_scen = None
    if arm == "troc_q_verifai_halton":
        vf_scen = load_verifai_robosuite_scenario("halton")
    elif arm == "troc_q_verifai_mix_ce":
        vf_scen = load_verifai_robosuite_scenario("ce")

    task = ScenicRobosuiteTask(unif_scen)
    random.seed(88881)
    np.random.seed(88881)
    eval_rand_params = [ScenicRobosuiteTask.extract_params(unif_scen.generate()[0]) for _ in range(n_eval)]
    random.seed(88882)
    np.random.seed(88882)
    eval_hard_params = [ScenicRobosuiteTask.extract_params(hard_scen.generate()[0]) for _ in range(n_eval)]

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
    uses_troc = arm != "DR"

    vf_feedback = None

    def sample_next():
        nonlocal vf_feedback
        if arm == "troc_q_verifai_halton":
            return ScenicRobosuiteTask.extract_params(vf_scen.generate()[0]), True
        if arm == "troc_q_verifai_mix_ce" and rng.random() < 0.30:
            sc, _ = vf_scen.generate(feedback=vf_feedback)
            vf_feedback = None
            return ScenicRobosuiteTask.extract_params(sc), True
        return ScenicRobosuiteTask.extract_params(unif_scen.generate()[0]), False

    t0 = time.monotonic()
    cur_params, from_vf = sample_next()
    raw_obs = task.reset(cur_params)
    obs_norm.update(raw_obs)
    obs = obs_norm.norm(raw_obs)
    ep_steps = 0
    ep_ever_lifted = False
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
                if from_vf and arm == "troc_q_verifai_mix_ce":
                    vf_feedback = 0.5 if ep_ever_lifted else -0.5
                cur_params, from_vf = sample_next()
                raw_obs = task.reset(cur_params)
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

        if uses_troc and rb.size >= 4096:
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

    rand_succ, rand_ret = run_eval(agent, obs_norm, task, eval_rand_params, horizon)
    hard_succ, hard_ret = run_eval(agent, obs_norm, task, eval_hard_params, horizon)
    audit = run_live_verifai_falsification(agent, obs_norm, task, horizon, seed=seed, n_iters=audit_iters)
    task.close()

    return {
        "env": "robosuite_scenic_verifai",
        "arm": arm,
        "seed": seed,
        "steps": n_updates * num_steps,
        "random/success": round(rand_succ, 4),
        "random/return": round(rand_ret, 2),
        "hard/success": round(hard_succ, 4),
        "hard/return": round(hard_ret, 2),
        **audit,
        "wins": wins,
        "qpi_steps": qpi_steps,
        "elapsed": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["troc_q_uniform", "troc_q_verifai_mix_ce"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[301, 302, 303, 304])
    ap.add_argument("--steps", type=int, default=250_000)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--audit-iters", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, args.steps, args.n_eval, args.horizon, args.audit_iters) for seed in args.seeds for arm in args.arms]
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
                f"[{idx}/{len(jobs)}] {r['arm']:22s} s={r['seed']} "
                f"rand={r['random/success']:.3f} hard={r['hard/success']:.3f} "
                f"vf_fail={r['live_vf_fail_rate']:.3f} ({r['elapsed']}s)",
                flush=True,
            )

    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
