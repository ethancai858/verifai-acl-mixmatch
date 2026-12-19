"""Batch 24: Universal Hard-Win Forgetting-Triggered PLTR (u_pltr) reproducer.

100% environment-agnostic, zero extra scouting steps, standard CleanRL shared-optimizer PPO.
Evaluates u_pltr against DR, paper_pvl (and suite_maxmc on FrozenLake) across
FrozenLake, CartPole, Acrobot, and Pendulum on frozen exam splits.

See docs/library_log.md (Batch 24) for pre-registered design and dev/holdout results.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acl_bench import envs
from acl_bench.exam.sets import PairSet, load_sets
from acl_bench.plr.fast import FastConfig, REWARD, evaluate, make_agent
from acl_bench.plr.levels import NEW, REPLAY, LevelConfig, LevelSampler
from acl_bench.plr.screen import PAPER, split_dev_test
from acl_bench.study.arms import BUDGET
from acl_bench.suite.exam import PASS_RATE, STARTS, exam_dir as suite_exam_dir, question_scores

ARMS = ("DR", "paper_pvl", "suite_maxmc", "u_pltr")
SUITE_MAXMC = dict(replay_prob=0.8, score="maxmc", beta=0.3, staleness=0.3, buffer=1000)


def load_task_sets(env_name: str, split: str) -> dict:
    if env_name == "frozenlake":
        raw = load_sets(str(suite_exam_dir("frozenlake")))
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
    if env_name == "frozenlake":
        out = {}
        for k, ps in sets.items():
            sc = question_scores(env, agent, ps)
            out[f"{k}/pass"] = float((sc >= PASS_RATE).mean())
            out[f"{k}/play"] = float(sc.mean())
        return out
    return evaluate(env, agent, sets)


def _discounted_returns(rewards: list[float], gamma: float, next_value: float) -> np.ndarray:
    T = len(rewards)
    out = np.zeros(T, dtype=np.float32)
    g = float(next_value)
    for t in reversed(range(T)):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


class RunningStats:
    """Exponentially weighted running mean and standard deviation."""

    def __init__(self, decay: float = 0.995):
        self.decay = decay
        self.w = 0.0
        self.mean = 0.0
        self.var = 1.0

    def update(self, x: float) -> None:
        self.w = self.decay * self.w + 1.0
        a = 1.0 / self.w
        dx = x - self.mean
        self.mean += a * dx
        self.var = (1.0 - a) * (self.var + a * dx * dx)

    @property
    def std(self) -> float:
        return float(max(np.sqrt(max(self.var, 1e-8)), 1e-3))


class PLTRBuffer:
    """Prioritized Hard-Win Level-Trajectory Buffer with online forgetting detection."""

    def __init__(self, max_slots: int = 256):
        self.max_slots = max_slots
        self.slots: list[dict] = []
        self.ptr = 0
        self.clock = 0

    def add(self, params: np.ndarray, obs: np.ndarray, cobs: np.ndarray,
            acts: np.ndarray, rets: np.ndarray, diff_pri: float) -> int:
        self.clock += 1
        item = {
            "params": params.copy(),
            "obs": obs.astype(np.float32),
            "cobs": cobs.astype(np.float32),
            "acts": acts.astype(np.int64),
            "rets": rets.astype(np.float32),
            "diff_pri": float(max(diff_pri, 1e-4)),
            "forget": 1.0,
            "last": self.clock,
            "wins": 1.0,
            "tries": 1.0,
        }
        if len(self.slots) < self.max_slots:
            self.slots.append(item)
            return len(self.slots) - 1
        idx = self.ptr
        self.slots[idx] = item
        self.ptr = (self.ptr + 1) % self.max_slots
        return idx

    def _weights(self) -> np.ndarray:
        n = len(self.slots)
        w = np.empty(n, dtype=np.float64)
        for i, s in enumerate(self.slots):
            wr = s["wins"] / max(s["tries"], 1.0)
            mastery_gate = 0.2 if (s["tries"] >= 6 and wr >= 0.9) else 1.0
            fg = float(np.clip(s["forget"], 0.1, 4.0))
            w[i] = s["diff_pri"] * fg * mastery_gate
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

    def report_replay(self, idx: int, success: bool, obs=None, cobs=None, acts=None, rets=None) -> None:
        if 0 <= idx < len(self.slots):
            s = self.slots[idx]
            s["wins"] += float(success)
            s["tries"] += 1.0
            if success and obs is not None:
                s["obs"] = obs.astype(np.float32)
                s["cobs"] = cobs.astype(np.float32)
                s["acts"] = acts.astype(np.int64)
                s["rets"] = rets.astype(np.float32)

    def sample_sil_batch(self, batch_size: int, rng: np.random.Generator):
        if len(self.slots) < 4:
            return None
        probs = self._weights()
        n_pick = min(16, len(self.slots))
        chosen = rng.choice(len(self.slots), size=n_pick, replace=True, p=probs)
        per = max(1, batch_size // n_pick)
        obs_l, cobs_l, act_l, ret_l, slot_ids = [], [], [], [], []
        for idx in chosen:
            tr = self.slots[int(idx)]
            L = len(tr["acts"])
            j = rng.integers(0, L, size=min(per, L))
            obs_l.append(tr["obs"][j])
            cobs_l.append(tr["cobs"][j])
            act_l.append(tr["acts"][j])
            ret_l.append(tr["rets"][j])
            slot_ids.append(np.full(len(j), int(idx), dtype=np.int64))
        return (
            torch.as_tensor(np.concatenate(obs_l)),
            torch.as_tensor(np.concatenate(cobs_l)),
            torch.as_tensor(np.concatenate(act_l)),
            torch.as_tensor(np.concatenate(ret_l)),
            np.concatenate(slot_ids),
        )

    def update_forgetting(self, slot_ids: np.ndarray, nll_vals: np.ndarray) -> None:
        for idx in np.unique(slot_ids):
            if 0 <= idx < len(self.slots):
                m = float(nll_vals[slot_ids == idx].mean())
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

    use_u = arm == "u_pltr"
    if use_u:
        base_levels = None
        pltr = PLTRBuffer(max_slots=256)
    else:
        if arm == "DR":
            lcfg = LevelConfig(replay_prob=0.0)
        elif arm == "paper_pvl":
            lcfg = replace(LevelConfig(), **PAPER)
        elif arm == "suite_maxmc":
            lcfg = replace(LevelConfig(), **SUITE_MAXMC)
        else:
            raise ValueError(arm)
        base_levels = LevelSampler(lcfg, bounds, lv_rng)
        pltr = None

    ret_stats = RunningStats(decay=0.995)
    win_g0s: list[float] = []
    win_minvs: list[float] = []

    r_step, r_term = REWARD.get(env_name, (0.0, 0.0))
    has_reward, balance = hasattr(env, "reward"), env.GOAL == "balance"
    K, T = cfg.n_envs, 1024 // cfg.n_envs
    n_iter = steps // (K * T)

    params = np.zeros((K, len(bounds)))
    slot = np.full(K, -1)
    mode = np.zeros(K, dtype=int)
    t_ep = np.zeros(K, dtype=int)
    ep_r, ep_v, ep_o, ep_co, ep_a = ([[] for _ in range(K)] for _ in range(5))
    streak = np.zeros(K, dtype=int)

    def start(k):
        if not use_u:
            p, i, m = base_levels.pick()
        elif len(pltr.slots) >= 24 and lv_rng.uniform() < 0.20:
            p, i = pltr.pick_level(lv_rng)
            m = REPLAY
        else:
            p, i, m = lo + span * lv_rng.uniform(size=len(lo)), -1, NEW
        params[k], slot[k], mode[k] = p, i, m
        s = env.sample_starts(p, 1, env_rng)[0]
        streak[k] = 0
        t_ep[k] = 0
        ep_r[k], ep_v[k], ep_o[k], ep_co[k], ep_a[k] = [], [], [], [], []
        return s

    state = np.stack([start(k) for k in range(K)])
    every = steps // n_checks
    next_check = every
    history = []
    stats = {"episodes": 0, "replays": 0, "sil_adds": 0}
    t0 = time.monotonic()

    for it in range(n_iter):
        b_obs = np.zeros((T, K, agent.a_in), dtype=np.float32)
        b_cobs = np.zeros((T, K, agent.c_in), dtype=np.float32)
        b_act = np.zeros((T, K), dtype=np.int64)
        b_logp = np.zeros((T, K), dtype=np.float32)
        b_val = np.zeros((T, K), dtype=np.float32)
        b_rew = np.zeros((T, K), dtype=np.float32)
        b_done = np.zeros((T, K), dtype=np.float32)

        for t in range(T):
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

            for k in range(K):
                ep_r[k].append(float(rew[k]))
                ep_v[k].append(float(b_val[t, k]))
                if use_u:
                    ep_o[k].append(obs[k].copy())
                    ep_co[k].append(cobs[k].copy())
                    ep_a[k].append(int(a_np[k]))
                if done[k]:
                    if term[k]:
                        nv = 0.0
                    else:
                        with torch.no_grad():
                            c = xc(env.observe(state[k:k + 1]).astype(np.float32), params[k:k + 1])
                            nv = float(agent.critic(torch.as_tensor(c)))
                    ret = float(sum(ep_r[k]))
                    if balance:
                        success = bool(streak[k] >= env.HOLD_STEPS)
                    elif env.GOAL == "return":
                        success = ret >= env.RETURN_THRESHOLD
                    else:
                        success = bool(term[k]) if env.GOAL == "reach" else not term[k]

                    if not use_u:
                        sc = base_levels.score(ep_r[k], ep_v[k], nv, cfg.gamma, cfg.lam, success, slot[k])
                        base_levels.report(params[k].copy(), slot[k], mode[k], sc, ret, success)
                    else:
                        rets_ep = _discounted_returns(ep_r[k], cfg.gamma, nv)
                        g0 = float(rets_ep[0])
                        min_v = float(np.min(ep_v[k]))
                        ret_stats.update(g0)

                        if mode[k] == REPLAY and slot[k] >= 0:
                            pltr.report_replay(
                                slot[k], success,
                                np.stack(ep_o[k]) if success else None,
                                np.stack(ep_co[k]) if success else None,
                                np.asarray(ep_a[k]) if success else None,
                                rets_ep if success else None,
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
                                pltr.add(params[k], np.stack(ep_o[k]), np.stack(ep_co[k]),
                                         np.asarray(ep_a[k]), rets_ep, hardness)
                                stats["sil_adds"] += 1

                    stats["episodes"] += 1
                    stats["replays"] += int(mode[k] == REPLAY)
                    state[k] = start(k)

        with torch.no_grad():
            nv = agent.critic(torch.as_tensor(xc(env.observe(state).astype(np.float32), params))).squeeze(1).numpy()
        adv = np.zeros((T, K), dtype=np.float32)
        last = np.zeros(K, dtype=np.float32)
        for t in reversed(range(T)):
            nnt = 1.0 - b_done[t]
            nxt = nv if t == T - 1 else b_val[t + 1]
            delta = b_rew[t] + cfg.gamma * nxt * nnt - b_val[t]
            last = delta + cfg.gamma * cfg.lam * nnt * last
            adv[t] = last
        ret_ = adv + b_val

        f = lambda x: torch.as_tensor(x.reshape(T * K, *x.shape[2:]))
        o, oc, ac, lp, ad, rt = map(f, (b_obs, b_cobs, b_act, b_logp, adv, ret_))
        keep = np.arange(T * K)
        mb = T * K // cfg.minibatches

        for _ in range(cfg.epochs):
            shuffle_rng.shuffle(keep)
            for s0 in range(0, len(keep) - mb + 1, mb):
                i = torch.as_tensor(keep[s0:s0 + mb])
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

        if use_u:
            scale = ret_stats.std
            for _ in range(4):
                batch = pltr.sample_sil_batch(256, sil_rng)
                if batch is None:
                    break
                so, sco, sac, srt, s_ids = batch
                with torch.no_grad():
                    sv_det = agent.critic(sco).squeeze(1)
                s_surp = torch.clamp((srt - sv_det) / scale, min=0.0, max=3.0)
                s_w = 0.5 + s_surp
                s_w = s_w / (s_w.mean() + 1e-6)
                s_logits = agent.actor(so)
                s_logp = torch.log_softmax(s_logits, dim=1)
                s_act_lp = s_logp.gather(1, sac[:, None]).squeeze(1)
                s_ent = -(s_logp.exp() * s_logp).sum(1).mean()
                pltr.update_forgetting(s_ids, (-s_act_lp.detach()).numpy())
                sv = agent.critic(sco).squeeze(1)
                s_vl = 0.5 * (torch.clamp((srt - sv) / scale, min=0.0) ** 2).mean()
                loss = 0.22 * (-(s_w * s_act_lp).mean() - 0.01 * s_ent) + 0.10 * s_vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()

        consumed = (it + 1) * K * T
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
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=("frozenlake", "cartpole", "acrobot", "pendulum"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--steps", type=int, help="defaults to calibrated env budget")
    ap.add_argument("--checks", type=int, default=10)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    steps = args.steps or BUDGET.get(args.env, 614_400)
    jobs = [(args.env, arm, seed, steps, args.checks, args.split)
            for seed in args.seeds for arm in args.arms]
    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.extend(r)
            print(f"[{idx}/{len(jobs)}] {args.env} {r[0]['arm']} seed={r[0]['seed']} ({r[0]['elapsed']}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
