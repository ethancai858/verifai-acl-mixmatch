"""Batch 25: Fresh-seed heldout confirmation of PLTR-TR (Drought-Gated Progressive
Trust-Region Prioritized Level-Trajectory Replay) across complex and classic ACL27 tasks.

Evaluates ONE single unified, environment-agnostic algorithm (`pltr_tr`) with zero
environment-specific branches, zero symmetry hacks, and zero extra scouting steps against
`DR`, `paper_pvl`, and `suite_maxmc` (Batch 21's exact PLR arm) on fresh seeds and untouched
held-out test splits (`verifai_test` / `calib_test` / `random` / `custom`).

Key components of `pltr_tr`:
1. Drought-gated Tier-0 Breakthrough Bootstrapping: activates only if < 8 real wins occur
   after 180 PPO updates; admits top-20% return breakthroughs (rp=0.10) with hybrid
   surplus + within-episode AWR step weights, and evicts all Tier-0 slots once >= 24 real
   Tier-1 Hard Wins enter the buffer.
2. Tier-1 Hard-Win Forgetting-Triggered PLTR (rp=0.20, keeping 80% fresh procedural tasks):
   admits wins with G_0 <= med_win_G0 or min_t V(s_t) <= med_win_minV, prioritized by
   difficulty x outcome need (1.2 - wr_ema) x sqrt(forgetting NLL) x staleness, with
   max_age=200 updates and trajectory refresh on replay wins.
3. Clipped Trust-Region Log-Likelihood Consolidation:
   pg_sil = -(w * clamp(log_pi - log_pi_ref, max=0.35)) + 0.35 * KL(pi_ref || pi),
   support floor log_pi_ref > -4.5, early stop at KL > 0.025, pure within-episode centered
   AWR weights on Tier-1 hard wins.
4. On-policy CVaR episode reweighting (1.35x if V(s_0) <= median G_0 else 0.70x).
"""
from __future__ import annotations

import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[2]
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

ARMS = ("DR", "paper_pvl", "suite_maxmc", "pltr_tr")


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


def _discounted_returns(rewards: list[float], gamma: float, next_value: float) -> np.ndarray:
    t_len = len(rewards)
    out = np.zeros(t_len, dtype=np.float32)
    g = float(next_value)
    for t in reversed(range(t_len)):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def _episode_awr_weights(rets_ep: np.ndarray, vals_ep: np.ndarray) -> np.ndarray:
    adv = rets_ep - vals_ep
    if len(adv) <= 2 or float(np.std(adv)) < 1e-6:
        return np.ones(len(adv), dtype=np.float32)
    z = (adv - float(np.mean(adv))) / (float(np.std(adv)) + 1e-6)
    w = np.exp(0.5 * np.clip(z, -2.0, 2.0))
    return (w / max(float(np.mean(w)), 1e-6)).astype(np.float32)


class RunningStats:
    def __init__(self, decay: float = 0.995):
        self.decay, self.w, self.mean, self.var = decay, 0.0, 0.0, 1.0

    def update(self, x: float) -> None:
        self.w = self.decay * self.w + 1.0
        a = 1.0 / self.w
        dx = x - self.mean
        self.mean += a * dx
        self.var = (1.0 - a) * (self.var + a * dx * dx)

    @property
    def std(self) -> float:
        return float(max(np.sqrt(max(self.var, 1e-8)), 1e-3))


class PLTRTRBuffer:
    """Two-tier Drought-Gated Progressive Hard-Win Buffer."""

    def __init__(self, max_slots: int = 256, max_age_updates: int = 200, nll_cap: float = 2.5):
        self.max_slots = max_slots
        self.max_age_updates = max_age_updates
        self.nll_cap = nll_cap
        self.slots: list[dict] = []
        self.ptr = 0
        self.clock = 0
        self.graduated = False

    def n_tier1(self) -> int:
        return sum(1 for s in self.slots if s["tier"] == 1)

    def add(
        self,
        params: np.ndarray,
        obs: np.ndarray,
        cobs: np.ndarray,
        acts: np.ndarray,
        rets: np.ndarray,
        step_w: np.ndarray,
        diff_pri: float,
        update_idx: int,
        g0: float,
        tier: int = 1,
    ) -> int:
        self.clock += 1
        item = {
            "params": params.copy(),
            "obs": obs.astype(np.float32),
            "cobs": cobs.astype(np.float32),
            "acts": acts.astype(np.int64),
            "rets": rets.astype(np.float32),
            "step_w": step_w.astype(np.float32),
            "diff_pri": float(max(diff_pri, 1e-4)),
            "forget": 1.0,
            "last": self.clock,
            "born": update_idx,
            "best_g0": float(g0),
            "tier": int(tier),
            "wins": float(tier == 1),
            "tries": 1.0,
            "wr_ema": 0.5 if tier == 1 else 0.1,
        }
        if tier == 1:
            t0_idx = [i for i, s in enumerate(self.slots) if s["tier"] == 0]
            if t0_idx and len(self.slots) >= self.max_slots // 2:
                idx = t0_idx[0]
                self.slots[idx] = item
                self._check_graduate()
                return idx
        if len(self.slots) < self.max_slots:
            self.slots.append(item)
            self._check_graduate()
            return len(self.slots) - 1
        idx = self.ptr
        self.slots[idx] = item
        self.ptr = (self.ptr + 1) % self.max_slots
        self._check_graduate()
        return idx

    def _check_graduate(self) -> None:
        if not self.graduated and self.n_tier1() >= 24:
            self.graduated = True
            self.slots = [s for s in self.slots if s["tier"] == 1]
            self.ptr = self.ptr % max(1, len(self.slots)) if len(self.slots) >= self.max_slots else 0

    def expire(self, update_idx: int) -> None:
        if self.max_age_updates <= 0 or not self.slots:
            return
        kept = [
            s
            for s in self.slots
            if (update_idx - s["born"]) <= (60 if s["tier"] == 0 else self.max_age_updates)
        ]
        if len(kept) != len(self.slots):
            self.slots = kept
            self.ptr = self.ptr % max(1, len(self.slots)) if len(self.slots) >= self.max_slots else 0

    def _weights(self) -> np.ndarray:
        n = len(self.slots)
        w = np.empty(n, dtype=np.float64)
        for i, s in enumerate(self.slots):
            wr = s["wins"] / max(s["tries"], 1.0)
            mastery_gate = 0.2 if (s["tries"] >= 6 and wr >= 0.9) else 1.0
            tier_boost = 1.5 if s["tier"] == 1 else 1.0
            need = float(np.clip(1.2 - s["wr_ema"], 0.15, 1.5))
            fg = float(np.clip(s["forget"], 0.3, self.nll_cap))
            w[i] = s["diff_pri"] * need * np.sqrt(fg) * mastery_gate * tier_boost
        w = np.maximum(w, 1e-6)
        return w / w.sum()

    def pick_level(self, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        self.clock += 1
        n = len(self.slots)
        p_s = self._weights()
        stale = np.array([self.clock - s["last"] for s in self.slots], dtype=np.float64)
        p_c = stale / stale.sum() if stale.sum() > 0 else np.full(n, 1.0 / n)
        p = 0.75 * p_s + 0.25 * p_c
        p = np.maximum(p, 0.0)
        p /= p.sum()
        idx = int(rng.choice(n, p=p))
        self.slots[idx]["last"] = self.clock
        return self.slots[idx]["params"].copy(), idx

    def report_replay(
        self,
        idx: int,
        success: bool,
        update_idx: int,
        obs=None,
        cobs=None,
        acts=None,
        rets=None,
        step_w=None,
        g0: float = -1e9,
    ) -> None:
        if 0 <= idx < len(self.slots):
            s = self.slots[idx]
            s["wins"] += float(success)
            s["tries"] += 1.0
            s["wr_ema"] = 0.7 * s["wr_ema"] + 0.3 * float(success)
            should_refresh = (
                success
                and obs is not None
                and (
                    s["tier"] == 0
                    or g0 >= s["best_g0"] - 0.1 * abs(s["best_g0"])
                    or update_idx - s["born"] > 30
                )
            ) or (s["tier"] == 0 and obs is not None and g0 > s["best_g0"])
            if should_refresh:
                s["obs"] = obs.astype(np.float32)
                s["cobs"] = cobs.astype(np.float32)
                s["acts"] = acts.astype(np.int64)
                s["rets"] = rets.astype(np.float32)
                s["step_w"] = step_w.astype(np.float32)
                s["born"] = update_idx
                s["best_g0"] = max(s["best_g0"], float(g0))
                if success:
                    s["tier"] = 1
                    self._check_graduate()

    def sample_sil_batch(self, batch_size: int, rng: np.random.Generator):
        if len(self.slots) < 4:
            return None
        probs = self._weights()
        n_pick = min(16, len(self.slots))
        chosen = rng.choice(len(self.slots), size=n_pick, replace=True, p=probs)
        per = max(1, batch_size // n_pick)
        obs_l, cobs_l, act_l, ret_l, sw_l, slot_ids, tier_l = [], [], [], [], [], [], []
        for idx in chosen:
            tr = self.slots[int(idx)]
            seq_len = len(tr["acts"])
            j = rng.integers(0, seq_len, size=min(per, seq_len))
            obs_l.append(tr["obs"][j])
            cobs_l.append(tr["cobs"][j])
            act_l.append(tr["acts"][j])
            ret_l.append(tr["rets"][j])
            sw_l.append(tr["step_w"][j])
            slot_ids.append(np.full(len(j), int(idx), dtype=np.int64))
            tier_l.append(np.full(len(j), float(tr["tier"]), dtype=np.float32))
        return (
            torch.as_tensor(np.concatenate(obs_l)),
            torch.as_tensor(np.concatenate(cobs_l)),
            torch.as_tensor(np.concatenate(act_l)),
            torch.as_tensor(np.concatenate(ret_l)),
            torch.as_tensor(np.concatenate(sw_l)),
            np.concatenate(slot_ids),
            torch.as_tensor(np.concatenate(tier_l)),
        )

    def update_forgetting(self, slot_ids: np.ndarray, nll_vals: np.ndarray) -> None:
        for idx in np.unique(slot_ids):
            if 0 <= idx < len(self.slots):
                m = float(np.clip(nll_vals[slot_ids == idx].mean(), 0.0, self.nll_cap))
                self.slots[idx]["forget"] = 0.6 * self.slots[idx]["forget"] + 0.4 * m


def run_one(job):
    env_name, arm, seed, steps, n_checks, split = job
    torch.set_num_threads(1)
    env = envs.get(env_name)
    sets = load_task_sets(env_name, split)

    lv_ss, env_ss, sh_ss, sil_ss = np.random.SeedSequence(seed).spawn(4)
    torch.manual_seed(seed)
    lv_rng = np.random.default_rng(lv_ss)
    env_rng = np.random.default_rng(env_ss)
    shuffle_rng = np.random.default_rng(sh_ss)
    sil_rng = np.random.default_rng(sil_ss)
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
        pltr = None
    else:
        base_levels = None
        pltr = PLTRTRBuffer(max_slots=256, max_age_updates=200, nll_cap=2.5)

    ret_stats = RunningStats(decay=0.995)
    win_g0s: list[float] = []
    win_minvs: list[float] = []
    all_g0s: list[float] = []
    total_real_wins = 0
    drought_triggered = False

    r_step, r_term = REWARD.get(env_name, (0.0, 0.0))
    has_reward, balance = hasattr(env, "reward"), env.GOAL == "balance"
    n_envs, n_steps = cfg.n_envs, 1024 // cfg.n_envs
    n_iter = steps // (n_envs * n_steps)

    params = np.zeros((n_envs, len(bounds)))
    slot = np.full(n_envs, -1)
    mode = np.zeros(n_envs, dtype=int)
    t_ep = np.zeros(n_envs, dtype=int)
    ep_r, ep_v, ep_o, ep_co, ep_a = ([[] for _ in range(n_envs)] for _ in range(5))
    ep_cvar_w = np.ones(n_envs, dtype=np.float32)
    streak = np.zeros(n_envs, dtype=int)

    def start(k):
        if use_base:
            p, i, m = base_levels.pick()
        else:
            in_t0_mode = drought_triggered and (not pltr.graduated)
            rp = 0.10 if in_t0_mode else 0.20
            min_buf = 12 if in_t0_mode else 24
            if len(pltr.slots) >= min_buf and lv_rng.uniform() < rp:
                p, i = pltr.pick_level(lv_rng)
                m = REPLAY
            else:
                p, i, m = lo + span * lv_rng.uniform(size=len(lo)), -1, NEW
        params[k], slot[k], mode[k] = p, i, m
        s = env.sample_starts(p, 1, env_rng)[0]
        streak[k] = 0
        t_ep[k] = 0
        ep_r[k], ep_v[k], ep_o[k], ep_co[k], ep_a[k] = [], [], [], [], []
        if (not use_base) and len(all_g0s) >= 24:
            with torch.no_grad():
                c = xc(env.observe(s[None]).astype(np.float32), p[None])
                v0_est = float(agent.critic(torch.as_tensor(c)))
            ep_cvar_w[k] = 1.35 if v0_est <= float(np.median(all_g0s)) else 0.70
        else:
            ep_cvar_w[k] = 1.0
        return s

    state = np.stack([start(k) for k in range(n_envs)])
    every = steps // n_checks
    next_check = every
    history = []
    stats = {"episodes": 0, "replays": 0, "sil_adds": 0, "tier0_adds": 0, "sil_kl_stops": 0}
    t0 = time.monotonic()

    for it in range(n_iter):
        b_obs = np.zeros((n_steps, n_envs, agent.a_in), dtype=np.float32)
        b_cobs = np.zeros((n_steps, n_envs, agent.c_in), dtype=np.float32)
        b_act = np.zeros((n_steps, n_envs), dtype=np.int64)
        b_logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_val = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_rew = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_done = np.zeros((n_steps, n_envs), dtype=np.float32)
        b_w = np.ones((n_steps, n_envs), dtype=np.float32)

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
            b_w[t] = ep_cvar_w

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
                if not use_base:
                    ep_o[k].append(obs[k].copy())
                    ep_co[k].append(cobs[k].copy())
                    ep_a[k].append(int(a_np[k]))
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
                        if success:
                            total_real_wins += 1
                        if (not drought_triggered) and it >= 180 and total_real_wins < 8:
                            drought_triggered = True
                        rets_ep = _discounted_returns(ep_r[k], cfg.gamma, nv)
                        vals_ep = np.asarray(ep_v[k], dtype=np.float32)
                        g0 = float(rets_ep[0])
                        min_v = float(np.min(vals_ep))
                        ret_stats.update(g0)
                        all_g0s.append(g0)
                        if len(all_g0s) > 256:
                            all_g0s.pop(0)
                        step_w = _episode_awr_weights(rets_ep, vals_ep)

                        if mode[k] == REPLAY and slot[k] >= 0:
                            pltr.report_replay(
                                slot[k],
                                success,
                                it,
                                np.stack(ep_o[k]),
                                np.stack(ep_co[k]),
                                np.asarray(ep_a[k]),
                                rets_ep,
                                step_w,
                                g0=g0,
                            )
                        elif success:
                            win_g0s.append(g0)
                            win_minvs.append(min_v)
                            if len(win_g0s) > 256:
                                win_g0s.pop(0)
                                win_minvs.pop(0)
                            if len(win_g0s) >= 12:
                                g0_med = float(np.median(win_g0s))
                                g0_sd = float(max(np.std(win_g0s), 1e-3))
                                mv_med = float(np.median(win_minvs))
                                mv_sd = float(max(np.std(win_minvs), 1e-3))
                                z_g0 = (g0_med - g0) / g0_sd
                                z_mv = (mv_med - min_v) / mv_sd
                                is_hard_win = (g0 <= g0_med) or (min_v <= mv_med)
                                hardness = float(np.exp(np.clip(0.5 * (z_g0 + z_mv), -1.0, 1.5)))
                            else:
                                is_hard_win = True
                                hardness = 1.0
                            if is_hard_win:
                                pltr.add(
                                    params[k],
                                    np.stack(ep_o[k]),
                                    np.stack(ep_co[k]),
                                    np.asarray(ep_a[k]),
                                    rets_ep,
                                    step_w,
                                    hardness,
                                    it,
                                    g0,
                                    tier=1,
                                )
                                stats["sil_adds"] += 1
                        elif (
                            drought_triggered
                            and (not pltr.graduated)
                            and total_real_wins < 32
                            and len(all_g0s) >= 32
                        ):
                            q80 = float(np.quantile(all_g0s, 0.80))
                            mu = float(np.mean(all_g0s))
                            sd = float(max(np.std(all_g0s), 1e-4))
                            if g0 >= q80 and g0 > mu + 0.5 * sd:
                                z_bt = float(np.clip((g0 - mu) / sd, 0.5, 2.5))
                                pltr.add(
                                    params[k],
                                    np.stack(ep_o[k]),
                                    np.stack(ep_co[k]),
                                    np.asarray(ep_a[k]),
                                    rets_ep,
                                    step_w,
                                    z_bt,
                                    it,
                                    g0,
                                    tier=0,
                                )
                                stats["tier0_adds"] += 1

                    stats["episodes"] += 1
                    stats["replays"] += int(mode[k] == REPLAY)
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

        o, oc, ac, lp, ad, rt, wt = map(flat, (b_obs, b_cobs, b_act, b_logp, adv, ret_, b_w))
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
                pg_i = torch.max(-a_ * ratio, -a_ * torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip))
                pg = (wt[i] * pg_i).sum() / wt[i].sum()
                vl = 0.5 * ((agent.critic(oc[i]).squeeze(1) - rt[i]) ** 2).mean()
                loss = pg - cfg.ent * ent + cfg.vf * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()

        if not use_base:
            pltr.expire(it)
            scale = ret_stats.std
            ref_actor = copy.deepcopy(agent.actor)
            for p_ in ref_actor.parameters():
                p_.requires_grad_(False)

            for _ in range(4):
                batch = pltr.sample_sil_batch(256, sil_rng)
                if batch is None:
                    break
                so, sco, sac, srt, s_sw, s_ids, s_tier = batch
                with torch.no_grad():
                    sv_det = agent.critic(sco).squeeze(1)
                    ref_logp = torch.log_softmax(ref_actor(so), dim=1)
                    ref_p = ref_logp.exp()
                    ref_act_lp = ref_logp.gather(1, sac[:, None]).squeeze(1)

                s_logits = agent.actor(so)
                s_logp = torch.log_softmax(s_logits, dim=1)
                s_act_lp = s_logp.gather(1, sac[:, None]).squeeze(1)
                s_ent = -(s_logp.exp() * s_logp).sum(1).mean()
                pltr.update_forgetting(s_ids, (-s_act_lp.detach()).numpy())

                kl_ref = (ref_p * (ref_logp - s_logp)).sum(1).mean()
                if float(kl_ref.detach()) > 0.025:
                    stats["sil_kl_stops"] += 1
                    break
                in_supp = (ref_act_lp > -4.5).float()
                s_surp = torch.clamp((srt - sv_det) / scale, min=0.0, max=3.0)
                w_surp = (0.5 + s_surp) / ((0.5 + s_surp).mean() + 1e-6)
                is_t0 = (s_tier < 0.5).float()
                s_w = (is_t0 * (0.5 * s_sw + 0.5 * w_surp) + (1.0 - is_t0) * s_sw) * in_supp
                if float(s_w.sum()) < 1e-6:
                    continue
                s_w = s_w / (s_w.mean() + 1e-6)
                pg_sil = -(s_w * torch.clamp(s_act_lp - ref_act_lp, max=0.35)).mean()
                sv = agent.critic(sco).squeeze(1)
                s_vl = 0.5 * (torch.clamp((srt - sv) / scale, min=0.0) ** 2).mean()
                loss = 0.22 * (pg_sil - 0.01 * s_ent) + 0.35 * kl_ref + 0.10 * s_vl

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
        row["sil_adds"] = stats["sil_adds"]
        row["tier0_adds"] = stats["tier0_adds"]
        row["sil_kl_stops"] = stats["sil_kl_stops"]
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--env", required=True, choices=("frozenlake", "cartpole", "acrobot", "pendulum", "lunarlander")
    )
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--checks", type=int, default=10)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    steps = args.steps or BUDGET.get(args.env, 614_400)
    jobs = [(args.env, arm, seed, steps, args.checks, args.split) for seed in args.seeds for arm in args.arms]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.extend(r)
            print(
                f"[{idx}/{len(jobs)}] {args.env} {r[0]['arm']} seed={r[0]['seed']} "
                f"({r[0]['elapsed']}s sil={r[0]['sil_adds']} t0={r[0]['tier0_adds']} kl={r[0]['sil_kl_stops']})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
