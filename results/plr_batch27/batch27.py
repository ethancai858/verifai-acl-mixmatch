"""Batch 27 fresh-seed holdout reproducer: Stratified Rollout Self-Annealing MaxMC (strat_decay_maxmc).

Evaluates DR, Batch 21's suite_maxmc (PLR), and strat_decay_maxmc under identical PPO
(FastConfig, lr=3e-4, 1024 transitions/update, 4 epochs, 4 minibatches), zero scouting,
zero off-policy actor cloning, and zero environment-specific branches.

strat_decay_maxmc combines three domain-general volatile-PLR mechanisms:
1. Deterministic rollout stratification across the K parallel environments (for K=8:
   1 proven-solvable anchor worker, 2 failure-weighted hard-frontier workers, 3 takeoff-ramp
   workers, and 2 always-fresh uniform workers; post-takeoff steady state = 62.5% fresh,
   25.0% hard frontier, 12.5% solvable anchor on every PPO rollout).
2. Self-annealing takeoff gate driven purely by the unbiased uniform-draw win-rate EMA
   (alpha = 0.02): pure MaxMC at 75% replay during takeoff (win_ema < 0.20), smoothly
   annealing the 3 ramp workers to fresh uniform draws over win_ema in [0.20, 0.55].
3. Failure-weighted hard-frontier ranking post-takeoff (maxmc * clip(1.15 - wr_ema, 0.15, 1.15),
   muting hopeless slots tries >= 6 with 0 wins to 0.05x and mastered slots tries >= 6 with
   wr >= 0.92 to 0.08x), paired with a dedicated proven-solvable anchor worker
   (wins >= 2 weighted by maxmc * (0.25 + wr_ema)) to stabilize advantage normalization and
   prevent catastrophic policy collapse.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acl_bench import envs
from acl_bench.exam.sets import PairSet, load_sets
from acl_bench.plr.fast import REWARD, FastConfig, evaluate, make_agent
from acl_bench.plr.levels import NEW, REPLAY, LevelConfig, LevelSampler
from acl_bench.plr.screen import PAPER, split_dev_test
from acl_bench.study.arms import BUDGET
from acl_bench.suite.arms import ARMS as SUITE_ARMS
from acl_bench.suite.exam import PASS_RATE, STARTS, question_scores
from acl_bench.suite.exam import exam_dir as suite_exam_dir

ARMS = ("DR", "paper_pvl", "suite_maxmc", "strat_decay_maxmc")


def load_task_sets(env_name: str, split: str) -> dict:
    if env_name in ("frozenlake", "lunarlander"):
        raw = load_sets(str(suite_exam_dir(env_name)))
        v = raw["verifai"]
        n_q = len(v) // STARTS
        idx = np.arange(0 if split == "dev" else 1, n_q, 2)
        rows = (idx[:, None] * STARTS + np.arange(STARTS)).ravel()
        v_sub = PairSet(
            f"verifai_{split}",
            v.params[rows],
            v.s0[rows],
            None if v.ref_fail_frac is None else v.ref_fail_frac[rows],
        )
        return {"random": raw["random"], f"verifai_{split}": v_sub, "custom": raw["custom"]}
    suites = split_dev_test(load_sets(envs.exam_dir(env_name)))
    return {k: suites[k] for k in ("random", f"calib_{split}", f"verifai_{split}") if k in suites}


def grade_task(env_name: str, env, agent, sets: dict) -> dict:
    if env_name in ("frozenlake", "lunarlander"):
        out = {}
        for k, ps in sets.items():
            sc = question_scores(env, agent, ps)
            out[f"{k}/pass"] = float((sc >= PASS_RATE).mean())
            out[f"{k}/play"] = float(sc.mean())
        return out
    return evaluate(env, agent, sets)


class StratifiedMaxMCBuffer:
    """Role-aware MaxMC replay buffer supporting takeoff, hard-frontier, and anchor picks."""

    def __init__(self, max_slots: int = 1000, beta: float = 0.3, staleness: float = 0.3):
        self.max_slots = max_slots
        self.beta = beta
        self.staleness = staleness
        self.slots: list[dict] = []
        self.clock = 0

    def _eff_score(self, s: dict, win_ema: float, role: str) -> float:
        base = max(1e-5, s["maxmc"])
        if win_ema < 0.20 or role == "takeoff":
            return base
        if role == "anchor":
            if s["wins"] >= 2:
                return base * (0.25 + s["wr_ema"])
            if s["wins"] >= 1:
                return base * 0.40
            return base * 0.05
        wr = s["wins"] / max(s["tries"], 1.0)
        if s["tries"] >= 6 and s["wins"] == 0:
            return base * 0.05
        if s["tries"] >= 6 and wr >= 0.92:
            return base * 0.08
        return base * float(np.clip(1.15 - s["wr_ema"], 0.15, 1.15))

    def report(
        self, params: np.ndarray, slot_idx: int, ret: float, vals: np.ndarray,
        success: bool, win_ema: float,
    ) -> None:
        self.clock += 1
        if 0 <= slot_idx < len(self.slots):
            s = self.slots[slot_idx]
            s["best"] = max(s["best"], float(ret))
            s["maxmc"] = float(np.mean(np.maximum(s["best"] - vals, 0.0)))
            s["wins"] += float(success)
            s["tries"] += 1.0
            s["wr_ema"] = 0.7 * s["wr_ema"] + 0.3 * float(success)
            s["last"] = self.clock
            return
        maxmc = float(np.mean(np.maximum(float(ret) - vals, 0.0)))
        item = {
            "params": params.copy(),
            "best": float(ret),
            "maxmc": maxmc,
            "wins": float(success),
            "tries": 1.0,
            "wr_ema": 0.5 if success else 0.15,
            "last": self.clock,
        }
        if len(self.slots) < self.max_slots:
            self.slots.append(item)
            return
        scores = np.array([self._eff_score(x, win_ema, "frontier") for x in self.slots])
        worst = int(np.argmin(scores))
        if self._eff_score(item, win_ema, "frontier") >= scores[worst]:
            self.slots[worst] = item

    def pick(self, rng: np.random.Generator, win_ema: float, role: str) -> tuple[np.ndarray, int]:
        self.clock += 1
        n = len(self.slots)
        scores = np.array([self._eff_score(x, win_ema, role) for x in self.slots], dtype=np.float64)
        order = np.argsort(-scores)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        p_s = ranks ** (-1.0 / self.beta)
        p_s /= p_s.sum()
        stale = np.array([self.clock - x["last"] for x in self.slots], dtype=np.float64)
        p_c = stale / stale.sum() if stale.sum() > 0 else np.full(n, 1.0 / n)
        p = (1.0 - self.staleness) * p_s + self.staleness * p_c
        p /= p.sum()
        idx = int(rng.choice(n, p=p))
        self.slots[idx]["last"] = self.clock
        return self.slots[idx]["params"].copy(), idx


def run_one(job):
    env_name, arm, seed, steps, n_checks, split = job
    torch.set_num_threads(1)
    env = envs.get(env_name)
    sets = load_task_sets(env_name, split)

    lv_ss, env_ss, sh_ss = np.random.SeedSequence(seed).spawn(3)
    torch.manual_seed(seed)
    lv_rng = np.random.default_rng(lv_ss)
    env_rng = np.random.default_rng(env_ss)
    shuffle_rng = np.random.default_rng(sh_ss)
    bounds = np.array([env.PARAM_BOUNDS[k] for k in env.PARAM_ORDER], dtype=np.float64)
    lo, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]

    cfg = FastConfig(seed=seed, steps=steps)
    agent = make_agent(env, bounds, cfg)
    xa, xc = agent.inputs
    opt = optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    use_base = arm in ("DR", "paper_pvl", "suite_maxmc")
    if use_base:
        if arm == "DR":
            lcfg = LevelConfig(replay_prob=0.0)
        elif arm == "paper_pvl":
            lcfg = replace(LevelConfig(), **PAPER)
        else:
            lcfg = SUITE_ARMS["PLR"]
        base_levels = LevelSampler(lcfg, bounds, lv_rng)
        buf = None
    else:
        base_levels = None
        buf = StratifiedMaxMCBuffer(max_slots=1000, beta=0.3, staleness=0.3)

    r_step, r_term = REWARD.get(env_name, (0.0, 0.0))
    has_reward, balance = hasattr(env, "reward"), env.GOAL == "balance"
    n_envs, n_steps = cfg.n_envs, 1024 // cfg.n_envs
    n_iter = steps // (n_envs * n_steps)

    n_anchor = max(1, n_envs // 8)
    n_frontier = max(1, n_envs // 4)
    n_always_fresh = max(2, n_envs // 4)
    ramp_end = n_envs - n_always_fresh

    params = np.zeros((n_envs, len(bounds)))
    slot = np.full(n_envs, -1)
    mode = np.zeros(n_envs, dtype=int)
    t_ep = np.zeros(n_envs, dtype=int)
    ep_r, ep_v = ([[] for _ in range(n_envs)] for _ in range(2))
    streak = np.zeros(n_envs, dtype=int)
    global_win_ema = 0.0
    stats = {"episodes": 0, "replays": 0, "wins": 0}

    def start(k):
        if use_base:
            p, i, m = base_levels.pick()
        else:
            ready = len(buf.slots) >= 100
            if ready and k < n_anchor:
                p, i = buf.pick(lv_rng, global_win_ema, "anchor")
                m = REPLAY
            elif ready and k < n_anchor + n_frontier:
                p, i = buf.pick(lv_rng, global_win_ema, "frontier")
                m = REPLAY
            elif ready and k < ramp_end:
                rp_extra = 1.0 - float(np.clip((global_win_ema - 0.20) / 0.35, 0.0, 1.0))
                if lv_rng.uniform() < rp_extra:
                    p, i = buf.pick(lv_rng, global_win_ema, "takeoff")
                    m = REPLAY
                else:
                    p, i, m = lo + span * lv_rng.uniform(size=len(lo)), -1, NEW
            else:
                p, i, m = lo + span * lv_rng.uniform(size=len(lo)), -1, NEW
        params[k], slot[k], mode[k] = p, i, m
        s = env.sample_starts(p, 1, env_rng)[0]
        streak[k] = 0
        t_ep[k] = 0
        ep_r[k], ep_v[k] = [], []
        return s

    state = np.stack([start(k) for k in range(n_envs)])
    every = steps // n_checks
    next_check = every
    history = []
    t0 = time.monotonic()

    for it in range(n_iter):
        b_obs = np.zeros((n_steps, n_envs, agent.a_in), dtype=np.float32)
        b_cobs = np.zeros((n_steps, n_envs, agent.c_in), dtype=np.float32)
        b_act = np.zeros((n_steps, n_envs), dtype=np.int64)
        b_logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_val = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_rew = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_done = np.zeros((n_steps, n_envs), dtype=np.float32)

        for t in range(n_steps):
            raw = env.observe(state).astype(np.float32)
            obs, cobs = xa(raw, params), xc(raw, params)
            with torch.no_grad():
                logits = agent.actor(torch.as_tensor(obs))
                logp_all = torch.log_softmax(logits, dim=1)
                a = torch.multinomial(logp_all.exp(), 1).squeeze(1)
                v = agent.critic(torch.as_tensor(cobs)).squeeze(1)
            a_np = a.numpy()
            b_obs[t], b_cobs[t], b_act[t] = obs, cobs, a_np
            b_logp[t] = logp_all.gather(1, a[:, None]).squeeze(1).numpy()
            b_val[t] = v.numpy()

            rew_env = env.reward(state, a_np, params) if has_reward else None
            state = env.step(state, a_np, params)
            term = env.terminated(state)
            if balance:
                streak[:] = np.where(env.upright(state), streak + 1, 0)
            t_ep += 1
            trunc = t_ep >= env.MAX_EPISODE_STEPS
            rew = rew_env if has_reward else np.where(term, r_term, r_step)
            b_rew[t] = rew
            done = term | trunc
            b_done[t] = done

            for k in range(n_envs):
                ep_r[k].append(float(rew[k]))
                ep_v[k].append(float(b_val[t, k]))
                if done[k]:
                    if term[k]:
                        nv = 0.0
                    else:
                        with torch.no_grad():
                            c = xc(env.observe(state[k : k + 1]).astype(np.float32), params[k : k + 1])
                            nv = float(agent.critic(torch.as_tensor(c)))
                    ret = float(sum(ep_r[k]))
                    if balance:
                        success = bool(streak[k] >= env.HOLD_STEPS)
                    elif env.GOAL == "return":
                        success = ret >= env.RETURN_THRESHOLD
                    else:
                        success = bool(term[k]) if env.GOAL == "reach" else not term[k]

                    if use_base:
                        sc = base_levels.score(ep_r[k], ep_v[k], nv, cfg.gamma, cfg.lam, success, slot[k])
                        base_levels.report(params[k].copy(), slot[k], mode[k], sc, ret, success)
                    else:
                        if mode[k] == NEW:
                            global_win_ema = 0.98 * global_win_ema + 0.02 * float(success)
                        buf.report(
                            params[k], slot[k], ret, np.asarray(ep_v[k], dtype=np.float32),
                            success, global_win_ema,
                        )

                    stats["episodes"] += 1
                    stats["replays"] += int(mode[k] == REPLAY)
                    stats["wins"] += int(success)
                    state[k] = start(k)

        with torch.no_grad():
            nv = agent.critic(torch.as_tensor(xc(env.observe(state).astype(np.float32), params))).squeeze(1).numpy()
        adv = np.zeros((n_steps, n_envs), dtype=np.float32)
        last = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(n_steps)):
            nnt = 1.0 - b_done[t]
            nxt = nv if t == n_steps - 1 else b_val[t + 1]
            delta = b_rew[t] + cfg.gamma * nxt * nnt - b_val[t]
            last = delta + cfg.gamma * cfg.lam * nnt * last
            adv[t] = last
        ret_ = adv + b_val

        def flat(x):
            return torch.as_tensor(x.reshape(n_steps * n_envs, *x.shape[2:]))

        o, oc, ac, lp, ad, rt = map(flat, (b_obs, b_cobs, b_act, b_logp, adv, ret_))
        keep = np.arange(n_steps * n_envs)
        mb = n_steps * n_envs // cfg.minibatches

        for _ in range(cfg.epochs):
            shuffle_rng.shuffle(keep)
            for s0 in range(0, len(keep) - mb + 1, mb):
                i = torch.as_tensor(keep[s0 : s0 + mb])
                logits = agent.actor(o[i])
                logp = torch.log_softmax(logits, dim=1)
                newlp = logp.gather(1, ac[i][:, None]).squeeze(1)
                ent = -(logp.exp() * logp).sum(1).mean()
                ratio = (newlp - lp[i]).exp()
                a_ = (ad[i] - ad[i].mean()) / (ad[i].std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)).mean()
                vl = 0.5 * ((agent.critic(oc[i]).squeeze(1) - rt[i]) ** 2).mean()
                loss = pg - cfg.ent * ent + cfg.vf * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()

        consumed = (it + 1) * n_envs * n_steps
        if consumed >= next_check or it == n_iter - 1:
            ev = grade_task(env_name, env, agent, sets)
            history.append({"env": env_name, "arm": arm, "seed": seed, "step": consumed, **ev})
            next_check += every

    elapsed = round(time.monotonic() - t0, 2)
    for row in history:
        row["elapsed"] = elapsed
        row["episodes"] = stats["episodes"]
        row["replays"] = stats["replays"]
        row["wins"] = stats["wins"]
        row["win_ema"] = round(global_win_ema, 3)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=("frozenlake", "cartpole", "acrobot", "pendulum", "lunarlander"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["DR", "suite_maxmc", "strat_decay_maxmc"])
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--checks", type=int, default=1)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    steps = args.steps or BUDGET.get(args.env, 11_264_000 if args.env == "lunarlander" else 614_400)
    jobs = [(args.env, arm, seed, steps, args.checks, args.split)
            for seed in args.seeds for arm in args.arms]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.extend(r)
            last = r[-1]
            vkey = [k for k in last if k.startswith("verifai_") and k.endswith("/pass")]
            ckey = [k for k in last if k.startswith("calib_") and k.endswith("/success")]
            mstr = f"ver={last[vkey[0]]:.3f}" if vkey else (f"cal={last[ckey[0]]:.3f}" if ckey else "")
            rkey = "random/pass" if "random/pass" in last else "random/success"
            print(f"[{idx}/{len(jobs)}] {args.env} {last['arm']} seed={last['seed']} "
                  f"({last['elapsed']}s {mstr} rand={last.get(rkey, 0):.3f} wema={last['win_ema']})",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
