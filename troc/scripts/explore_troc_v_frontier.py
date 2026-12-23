"""Frontier Exploration Wave: Combining 2025-2026 Literature Ideas with TROC-V on Countdown RLVR.

Tests 5 distinct zero-extra-rollout extensions against our current champion `troc_v_base`
(`free_re_dapo`) at strictly matched rollout budget (1,600 groups x 8 completions):
  1. troc_v_base      : Current champion (Uniform DAPO + Snapshot-KL Verified-Win Consolidation).
  2. troc_v_ent_tok   : High-Entropy 80/20 Token-Weighted Phase-2 Consolidation (Wang et al. 2025).
  3. troc_v_eapo      : Asymmetric High-Entropy Phase-1 DAPO (EAPO 2026) + TROC-V Phase 2.
  4. troc_v_fork_dpo  : Prefix-Aligned Fork-Token Contrastive Snapshot-KL Consolidation.
  5. troc_v_her       : Zero-Rollout Hindsight Goal Relabeling (HER-TROC-V) on all-0 failures.
  6. troc_v_her_combo : HER-TROC-V + High-Entropy Token Credit + EAPO Phase 1.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from llm_countdown_rlvr import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    CausalTransformerLM,
    decode_ids,
    encode_str,
    grpo_update_on_batch,
    make_countdown,
    verify_countdown,
)
from llm_r1zero_countdown import (
    evaluate_r1zero,
    make_r1zero_eval_sets,
    train_r1zero_base,
)

ARMS = (
    "troc_v_base",
    "troc_v_ent_tok",
    "troc_v_eapo",
    "troc_v_fork_dpo",
    "troc_v_her",
    "troc_v_her_combo",
    "troc_v_her_add",
    "troc_v_her_eapo_add",
)


def extract_hindsight_target(nums: list[int], gen_str: str) -> int | None:
    """Exact 0%-FP parser: if `gen_str` is a valid full reduction of `nums`, return its realized target in [1, 99]."""
    parts = [p.strip() for p in gen_str.split(";") if p.strip()]
    if len(parts) != len(nums) - 1:
        return None
    avail = Counter(nums)
    last_val = None
    for part in parts:
        if "=" not in part:
            return None
        lhs, rhs = part.split("=", 1)
        if not rhs.isdigit():
            return None
        res = int(rhs)
        op_found = None
        for op in ("+", "-", "*"):
            if op in lhs:
                op_found = op
                break
        if op_found is None:
            return None
        a_s, b_s = lhs.split(op_found, 1)
        if not (a_s.isdigit() and b_s.isdigit()):
            return None
        a, b = int(a_s), int(b_s)
        if op_found == "+":
            expected = a + b
        elif op_found == "-":
            expected = a - b
        else:
            expected = a * b
        if expected != res:
            return None
        if avail[a] <= 0:
            return None
        avail[a] -= 1
        if avail[b] <= 0:
            return None
        avail[b] -= 1
        avail[res] += 1
        last_val = res
    if last_val is None or not (1 <= last_val <= 99):
        return None
    return last_val


def make_hindsight_seq(nums: list[int], realized_target: int, gen_str: str) -> tuple[torch.Tensor, int] | None:
    """Relabel prompt target to `realized_target` and build exact (seq[1, L], prompt_len) tensor."""
    new_prompt = ",".join(str(n) for n in nums) + f"={realized_target}?"
    p_ids = [BOS_ID] + encode_str(new_prompt)
    c_ids = encode_str(gen_str) + [EOS_ID]
    full = p_ids + c_ids
    if len(full) > 64:
        return None
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def eapo_grpo_update_on_batch(
    model: CausalTransformerLM,
    ref_model: CausalTransformerLM,
    opt: torch.optim.Optimizer,
    batch_items: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]],
    kl_coef: float = 0.01,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    epochs: int = 2,
) -> int:
    """EAPO (2026): Asymmetric high-entropy token weighting in Phase-1 DAPO.

    Boosts positive advantages at high-entropy forking tokens while dampening negative
    advantages at uncertain branch points to preserve multi-step exploration.
    """
    valid = []
    for seq, plen, rewards, gen_lp in batch_items:
        r = torch.as_tensor(rewards, dtype=torch.float32)
        if float(r.std()) < 1e-6:
            continue
        adv = (r - r.mean()) / (r.std() + 1e-6)
        x, y = seq[:, :-1], seq[:, 1:]
        cm = torch.zeros_like(y, dtype=torch.float32)
        cm[:, plen - 1 :] = (y[:, plen - 1 :] != PAD_ID).float()
        with torch.no_grad():
            ref_lp = F.log_softmax(ref_model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1) if kl_coef > 0.0 else None
            olp_all = F.log_softmax(model(x), dim=-1)
            ent = -(olp_all.exp() * olp_all).sum(-1)
            mean_ent = ((ent * cm).sum(dim=1, keepdim=True) / cm.sum(dim=1, keepdim=True).clamp_min(1.0)).clamp_min(1e-4)
            h_rel = torch.clamp(ent / mean_ent, 0.25, 3.0)
            # Asymmetric EAPO weights: boost A>0 on high-H tokens, dampen A<0 on high-H tokens
            pos_w = torch.clamp(0.75 + 0.25 * h_rel, 0.75, 1.75)
            neg_w = torch.clamp(1.0 / (0.75 + 0.25 * h_rel), 0.50, 1.25)
            a_mat = adv.unsqueeze(1).expand_as(ent)
            tok_w = torch.where(a_mat >= 0.0, pos_w, neg_w)
        valid.append((x, y, cm, adv, gen_lp, ref_lp, tok_w))
    if not valid:
        return 0

    for _ in range(epochs):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for x, y, cm, adv, old_lp, ref_lp, tok_w in valid:
            tc = cm.sum().clamp_min(1.0)
            new_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(torch.clamp(new_lp - old_lp, -5.0, 5.0))
            a = adv.unsqueeze(1)
            pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)) * tok_w
            if kl_coef > 0.0 and ref_lp is not None:
                kl = torch.exp(torch.clamp(ref_lp - new_lp, -5.0, 5.0)) - (ref_lp - new_lp) - 1.0
                g_loss = ((pg + kl_coef * kl) * cm).sum() / tc
            else:
                g_loss = (pg * cm).sum() / tc
            total_loss = total_loss + g_loss / len(valid)
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return len(valid)


def first_fork_index(seq_pos: torch.Tensor, seq_neg: torch.Tensor, plen: int) -> int:
    """Find the first completion token index (in y = seq[:, 1:]) where positive and negative diverge."""
    y_pos = seq_pos[0, 1:]
    y_neg = seq_neg[0, 1:]
    start = plen - 1
    lim = min(len(y_pos), len(y_neg))
    for i in range(start, lim):
        if int(y_pos[i]) != int(y_neg[i]):
            return i
    return start


def frontier_consolidation(
    model: CausalTransformerLM,
    opt: torch.optim.Optimizer,
    win_buf: list[tuple[torch.Tensor, int, float, torch.Tensor | None]],
    her_buf: list[tuple[torch.Tensor, int, float]],
    np_rng: np.random.Generator,
    use_ent_tok: bool = False,
    use_fork_dpo: bool = False,
    use_her: bool = False,
    her_additive: bool = False,
    her_frac: float = 0.35,
    batch_k: int = 12,
    n_steps: int = 6,
    kl_cap: float = 0.03,
) -> int:
    """Unified Phase-2 Snapshot-KL consolidation supporting entropy token credit, fork DPO, and HER."""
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
        if her_additive:
            n_win = batch_k
            n_her = 5 if (w_her is not None) else 0
        else:
            n_her = round(batch_k * her_frac) if (w_her is not None) else 0
            n_win = batch_k - n_her

        win_idxs = np_rng.choice(len(win_buf), size=min(n_win, len(win_buf)), replace=True, p=w_win)
        her_idxs = np_rng.choice(len(her_buf), size=min(n_her, len(her_buf)), replace=True, p=w_her) if n_her > 0 else []

        items: list[tuple[torch.Tensor, int, torch.Tensor | None, float]] = []
        for ii in win_idxs:
            s_p, pl, _, s_n = win_buf[int(ii)]
            items.append((s_p, pl, s_n if use_fork_dpo else None, 1.0))
        for ii in her_idxs:
            s_h, pl, _ = her_buf[int(ii)]
            # Gentle weight on hindsight relabels so true goal-directed wins remain primary
            items.append((s_h, pl, None, 0.85))
        if not items:
            break

        opt.zero_grad()
        tot_loss = torch.tensor(0.0)
        tot_kl = 0.0
        for s_pos, plen, s_neg, item_scale in items:
            x, y = s_pos[:, :-1], s_pos[:, 1:]
            cm = torch.zeros_like(y, dtype=torch.float32)
            cm[:, plen - 1 :] = (y[:, plen - 1 :] != PAD_ID).float()
            tc = cm.sum().clamp_min(1.0)
            with torch.no_grad():
                slp_all = F.log_softmax(snap(x), dim=-1)
                sp = slp_all.exp()
                s_act_lp = slp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                if use_ent_tok:
                    ent = -(sp * slp_all).sum(-1)
                    mean_ent = ((ent * cm).sum() / tc).clamp_min(1e-4)
                    tok_w = torch.clamp(ent / mean_ent, 0.25, 3.0) * cm
                    tok_w = tok_w / tok_w.sum().clamp_min(1e-6)
                else:
                    tok_w = cm / tc
            lp_all = F.log_softmax(model(x), dim=-1)
            act_lp = lp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            kl_s = ((sp * (slp_all - lp_all)).sum(-1) * cm).sum() / tc
            tot_kl += float(kl_s.detach()) / len(items)
            pg_w = -(torch.clamp(act_lp - s_act_lp, max=0.50) * tok_w).sum()
            item_loss = item_scale * 0.75 * pg_w + 0.30 * kl_s

            # Prefix-aligned fork-token contrastive term (only on the local divergence window!)
            if s_neg is not None:
                fork_i = first_fork_index(s_pos, s_neg, plen)
                xn, yn = s_neg[:, :-1], s_neg[:, 1:]
                fmask = torch.zeros_like(yn, dtype=torch.float32)
                end_i = min(yn.shape[1], fork_i + 5)
                fmask[:, fork_i:end_i] = (yn[:, fork_i:end_i] != PAD_ID).float()
                fc = fmask.sum()
                if float(fc) > 0.0:
                    with torch.no_grad():
                        sn_lp = F.log_softmax(snap(xn), dim=-1).gather(-1, yn.unsqueeze(-1)).squeeze(-1)
                    mn_lp = F.log_softmax(model(xn), dim=-1).gather(-1, yn.unsqueeze(-1)).squeeze(-1)
                    # Bounded negative push strictly at the diverging fork window
                    neg_delta = (torch.clamp(mn_lp - sn_lp, min=-0.50, max=0.50) * fmask).sum() / fc
                    item_loss = item_loss + 0.20 * neg_delta

            tot_loss = tot_loss + item_loss / len(items)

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

    eval_sets = make_r1zero_eval_sets()
    train_pool = [make_countdown(rng.choice([2, 3, 4]), rng) for _ in range(3600)]

    model = CausalTransformerLM()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_np.items()})
    base_ev = evaluate_r1zero(model, eval_sets)
    ref_model = copy.deepcopy(model)
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    use_ent_tok = arm in ("troc_v_ent_tok", "troc_v_her_combo")
    use_eapo = arm in ("troc_v_eapo", "troc_v_her_combo", "troc_v_her_eapo_add")
    use_fork_dpo = arm == "troc_v_fork_dpo"
    use_her = arm in ("troc_v_her", "troc_v_her_combo", "troc_v_her_add", "troc_v_her_eapo_add")
    her_additive = arm in ("troc_v_her_add", "troc_v_her_eapo_add")

    win_buf: list[tuple[torch.Tensor, int, float, torch.Tensor | None]] = []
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

        seq, plen = model.generate_batch(encode_str(prob["prompt"]), n_samples=group_size, max_new=36, temp=1.0)
        groups_spent += 1
        gens = [decode_ids(seq[i, plen:].tolist()) for i in range(group_size)]
        rewards = np.array(
            [1.0 if verify_countdown(prob["nums"], prob["target"], g) else 0.0 for g in gens],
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
            win_is = [i for i in range(group_size) if rewards[i] > 0.5]
            lose_is = [i for i in range(group_size) if rewards[i] < 0.5]
            neg_seq = seq[lose_is[0] : lose_is[0] + 1].detach().clone() if lose_is else None
            for wi in win_is[:2]:
                win_buf.append((seq[wi : wi + 1].detach().clone(), plen, pri, neg_seq))
            while len(win_buf) > 400:
                win_buf.pop(0)
        elif use_her and pr == 0.0:
            # Zero-Rollout Hindsight Goal Relabeling on ALL-ZERO failed groups (hard k>=3 if additive)
            min_k = 3 if her_additive else 2
            if len(prob["nums"]) >= min_k:
                seen_t: set[int] = set()
                for g in gens:
                    ht = extract_hindsight_target(prob["nums"], g)
                    if ht is not None and ht != prob["target"] and ht not in seen_t:
                        hpair = make_hindsight_seq(prob["nums"], ht, g)
                        if hpair is not None:
                            h_seq, h_plen = hpair
                            h_pri = float((len(prob["nums"]) / 4.0) ** 3 + 0.05)
                            her_buf.append((h_seq, h_plen, h_pri))
                            seen_t.add(ht)
                            her_harvested += 1
                            while len(her_buf) > 500:
                                her_buf.pop(0)
                            if len(seen_t) >= (2 if her_additive else 1):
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
                rft_steps += frontier_consolidation(
                    model,
                    opt,
                    win_buf,
                    her_buf,
                    np_rng,
                    use_ent_tok=use_ent_tok,
                    use_fork_dpo=use_fork_dpo,
                    use_her=use_her,
                    her_additive=her_additive,
                    her_frac=0.35,
                    batch_k=12,
                    n_steps=6,
                    kl_cap=0.03,
                )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_r1zero(model, eval_sets)

    ev = evaluate_r1zero(model, eval_sets)
    return {
        "env": "r1zero_countdown_frontier",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "her_harvested": her_harvested,
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "base_mean": round(base_ev["mean_k2_4"], 4),
        "p50_mean": round(ckpts.get("p50", {}).get("mean_k2_4", 0.0), 4),
        "mean_k2_4": round(ev["mean_k2_4"], 4),
        "hard_k3_4": round(ev["hard_k3_4"], 4),
        "k2": round(ev["k2"], 4),
        "k3": round(ev["k3"], 4),
        "k4": round(ev["k4"], 4),
        "elapsed": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[402, 403, 404, 405])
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
    base_states = {s: train_r1zero_base(s, n_steps=args.base_steps, cache_dir=args.cache_dir) for s in args.seeds}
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
                f"[{idx}/{len(jobs)}] {r['arm']:17s} s={r['seed']} "
                f"mean={r['mean_k2_4']:.3f} hard={r['hard_k3_4']:.3f} "
                f"[k2={r['k2']:.2f} k3={r['k3']:.2f} k4={r['k4']:.2f}] "
                f"p50={r['p50_mean']:.3f} her={r['her_harvested']} ({r['elapsed']}s)",
                flush=True,
            )
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
