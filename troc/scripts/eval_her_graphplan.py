"""Zero-Rollout Hindsight Goal Relabeling (HER-TROC-V) + EAPO on GraphPlan RLVR.

Converts discarded ALL-ZERO failed graph walks into 0%-FP BFS-verified shortest-path
training trajectories by relabeling the query destination `goal` to the walk's realized
endpoint (for simple shortest paths of hop length L_her in {2, 3, 4}), and consolidates
them additively inside TROC-V's moving-snapshot KL <= 0.03 trust region at zero extra
rollout tokens.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from explore_troc_v_frontier import eapo_grpo_update_on_batch
from llm_countdown_rlvr import grpo_update_on_batch
from llm_r1zero_graphplan import (
    GP_BOS,
    GP_EOS,
    GP_PAD,
    GraphLM,
    _bfs_dist,
    evaluate_gp,
    gp_decode,
    gp_encode,
    make_gp_eval_sets,
    make_graph_problem,
    train_graph_base,
    verify_graph_path,
)

ARMS = ("troc_v_base", "her_troc_v", "her_eapo_troc_v")


def extract_hindsight_graph_path(prob: dict, gen_str: str) -> tuple[int, int] | None:
    """If `gen_str` is a valid simple shortest path from start to some dst != goal with L in [2, 4], return (dst, L)."""
    parts = gen_str.strip().split("-")
    if len(parts) < 3 or len(parts) > 5:
        return None
    if not all(p.isdigit() for p in parts):
        return None
    nodes = [int(p) for p in parts]
    if nodes[0] != prob["start"] or nodes[-1] == prob["goal"]:
        return None
    if len(set(nodes)) != len(nodes):
        return None
    edges = prob["edges"]
    for i in range(len(nodes) - 1):
        if (nodes[i], nodes[i + 1]) not in edges:
            return None
    hop_len = len(nodes) - 1
    if _bfs_dist(prob["adj"], prob["start"], nodes[-1]) != hop_len:
        return None
    return nodes[-1], hop_len


def make_hindsight_gp_seq(prob: dict, realized_goal: int, gen_str: str) -> tuple[torch.Tensor, int] | None:
    prefix = prob["prompt"].rsplit("?", 1)[0]
    new_prompt = f"{prefix}?{realized_goal}"
    p_ids = [GP_BOS] + gp_encode(new_prompt)
    c_ids = gp_encode(gen_str) + [GP_EOS]
    full = p_ids + c_ids
    if len(full) > 128:
        return None
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def additive_her_consolidation(
    model: GraphLM,
    opt: torch.optim.Optimizer,
    win_buf: list[tuple[torch.Tensor, int, float]],
    her_buf: list[tuple[torch.Tensor, int, float]],
    np_rng: np.random.Generator,
    use_her: bool = False,
    n_win: int = 12,
    n_her: int = 6,
    n_steps: int = 6,
    kl_cap: float = 0.03,
) -> int:
    """Snapshot-KL consolidation with additive multi-hop hindsight breakthroughs."""
    snap = copy.deepcopy(model)
    for p_ in snap.parameters():
        p_.requires_grad_(False)

    w_win = np.array([x[2] for x in win_buf], dtype=np.float64)
    w_win /= w_win.sum()
    w_her = None
    if use_her and len(her_buf) >= 8:
        w_her = np.array([x[2] for x in her_buf], dtype=np.float64)
        w_her /= w_her.sum()

    done = 0
    for _ in range(n_steps):
        items: list[tuple[torch.Tensor, int, float]] = []
        for ii in np_rng.choice(len(win_buf), size=min(n_win, len(win_buf)), replace=True, p=w_win):
            s_p, pl, _ = win_buf[int(ii)]
            items.append((s_p, pl, 1.0))
        if w_her is not None:
            for ii in np_rng.choice(len(her_buf), size=min(n_her, len(her_buf)), replace=True, p=w_her):
                s_h, pl, _ = her_buf[int(ii)]
                items.append((s_h, pl, 0.90))
        if not items:
            break

        opt.zero_grad()
        tot_loss = torch.tensor(0.0)
        tot_kl = 0.0
        for s_seq, plen, scale in items:
            x, y = s_seq[:, :-1], s_seq[:, 1:]
            cm = torch.zeros_like(y, dtype=torch.float32)
            cm[:, plen - 1 :] = (y[:, plen - 1 :] != GP_PAD).float()
            tc = cm.sum().clamp_min(1.0)
            with torch.no_grad():
                slp_all = F.log_softmax(snap(x), dim=-1)
                sp = slp_all.exp()
                s_act_lp = slp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            lp_all = F.log_softmax(model(x), dim=-1)
            act_lp = lp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            kl_s = ((sp * (slp_all - lp_all)).sum(-1) * cm).sum() / tc
            tot_kl += float(kl_s.detach()) / len(items)
            pg_w = -(torch.clamp(act_lp - s_act_lp, max=0.50) * cm).sum() / tc
            tot_loss = tot_loss + (scale * 0.75 * pg_w + 0.30 * kl_s) / len(items)

        if tot_kl > kl_cap:
            break
        tot_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done += 1
    return done


def run_one(job):
    arm, seed, total_groups, group_size, batch_prompts, lr, base_np = job
    torch.set_num_threads(1)
    rng = random.Random(seed * 1009 + 3)
    np_rng = np.random.default_rng(seed * 1009 + 13)
    torch.manual_seed(seed)

    eval_sets = make_gp_eval_sets()
    train_pool = [make_graph_problem(rng.choice([2, 3, 4]), rng) for _ in range(3600)]

    model = GraphLM()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_np.items()})
    base_ev = evaluate_gp(model, eval_sets)
    ref_model = copy.deepcopy(model)
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    use_her = arm in ("her_troc_v", "her_eapo_troc_v")
    use_eapo = arm == "her_eapo_troc_v"

    win_buf: list[tuple[torch.Tensor, int, float]] = []
    her_buf: list[tuple[torch.Tensor, int, float]] = []
    pending_batch: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]] = []

    t0 = time.monotonic()
    groups_spent = 0
    nonzero_groups = 0
    her_harvested = 0
    opt_steps = 0
    rft_steps = 0
    ckpts: dict[str, dict[str, float]] = {}
    ckpt_marks = {int(total_groups * f): f"p{int(f * 100)}" for f in (0.50,)}

    while groups_spent < total_groups:
        prog = groups_spent / max(1, total_groups)
        opt.param_groups[0]["lr"] = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        prob = train_pool[int(np_rng.integers(len(train_pool)))]

        seq, plen = model.generate_batch(gp_encode(prob["prompt"]), n_samples=group_size, max_new=16, temp=1.0)
        groups_spent += 1
        gens = [gp_decode(seq[i, plen:].tolist()) for i in range(group_size)]
        rewards = np.array(
            [1.0 if verify_graph_path(prob["edges"], prob["start"], prob["goal"], g) else 0.0 for g in gens],
            dtype=np.float32,
        )
        pr = float(rewards.mean())
        is_useful = 0.0 < pr < 1.0
        if is_useful:
            nonzero_groups += 1

        gen_lp = None
        if is_useful:
            with torch.no_grad():
                x, y = seq[:, :-1], seq[:, 1:]
                gen_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()

        if 0.0 < pr <= 0.75:
            pri = float((1.0 - pr) ** 2.0 + 0.10)
            for wi in [i for i in range(group_size) if rewards[i] > 0.5][:2]:
                win_buf.append((seq[wi : wi + 1].detach().clone(), plen, pri))
            while len(win_buf) > 400:
                win_buf.pop(0)
        elif use_her and pr == 0.0:
            # Harvest up to 2 distinct verified shortest-path hindsight relabels from all-0 groups
            seen_goals: set[int] = set()
            for g in gens:
                hinfo = extract_hindsight_graph_path(prob, g)
                if hinfo is None:
                    continue
                h_goal, h_len = hinfo
                if h_goal in seen_goals:
                    continue
                hpair = make_hindsight_gp_seq(prob, h_goal, g)
                if hpair is None:
                    continue
                h_seq, h_plen = hpair
                # Strongly prioritize multi-hop L=3,4 hindsight discoveries
                h_pri = float((h_len / 4.0) ** 3 + 0.05)
                her_buf.append((h_seq, h_plen, h_pri))
                seen_goals.add(h_goal)
                her_harvested += 1
                while len(her_buf) > 500:
                    her_buf.pop(0)
                if len(seen_goals) >= 2:
                    break

        if is_useful:
            pending_batch.append((seq, plen, rewards, gen_lp))
        if (len(pending_batch) >= batch_prompts or groups_spent == total_groups) and pending_batch:
            if use_eapo:
                eapo_grpo_update_on_batch(
                    model, ref_model, opt, pending_batch, kl_coef=0.01, eps_low=0.2, eps_high=0.28, epochs=2
                )
            else:
                grpo_update_on_batch(
                    model, ref_model, opt, pending_batch, kl_coef=0.01, eps_low=0.2, eps_high=0.28, epochs=2
                )
            opt_steps += 1
            pending_batch = []
            if len(win_buf) >= 16:
                rft_steps += additive_her_consolidation(
                    model, opt, win_buf, her_buf, np_rng, use_her=use_her, n_win=12, n_her=6, n_steps=6, kl_cap=0.03
                )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_gp(model, eval_sets)

    ev = evaluate_gp(model, eval_sets)
    return {
        "env": "r1zero_graphplan_her",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "her_harvested": her_harvested,
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "base_mean": round(base_ev["mean_L2_4"], 4),
        "p50_mean": round(ckpts.get("p50", {}).get("mean_L2_4", 0.0), 4),
        "mean_L2_4": round(ev["mean_L2_4"], 4),
        "hard_L3_4": round(ev["hard_L3_4"], 4),
        "gain_mean": round(ev["mean_L2_4"] - base_ev["mean_L2_4"], 4),
        "L2": round(ev["L2"], 4),
        "L3": round(ev["L3"], 4),
        "L4": round(ev["L4"], 4),
        "elapsed": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503, 504, 505, 506])
    ap.add_argument("--groups", type=int, default=1600)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-steps", type=int, default=700)
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR.parent / ".sft_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_states = {s: train_graph_base(s, n_steps=args.base_steps, cache_dir=args.cache_dir) for s in args.seeds}
    jobs = [
        (arm, seed, args.groups, args.group_size, args.batch_prompts, args.lr, base_states[seed])
        for seed in args.seeds
        for arm in args.arms
    ]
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
                f"[{idx}/{len(jobs)}] {r['arm']:16s} s={r['seed']} "
                f"mean={r['mean_L2_4']:.3f} ({r['gain_mean']:+.3f}) hard={r['hard_L3_4']:.3f} "
                f"[L2={r['L2']:.2f} L3={r['L3']:.2f} L4={r['L4']:.2f}] her={r['her_harvested']} ({r['elapsed']}s)",
                flush=True,
            )
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
