"""DeepSeek-R1-Zero / TinyZero Countdown RLVR Benchmark (Syntax-Only Pretrained Base LM).

Unlike over-supervised SFT (where the model already saw 50,000 optimal solutions and is near
its pass@8 ceiling), this faithfully mirrors DeepSeek-R1-Zero / TinyZero:
  - Base LM pretraining teaches 100% of Countdown syntax and exact 2-digit arithmetic (+, -, *)
    using mostly random valid derivations (85% mismatched solvable target, 15% matched), so
    the Base LM starts at realistic low accuracy (~0.15-0.25) with MASSIVE RLVR headroom
    (pass@8 ~ 0.55-0.85, RLVR ceiling ~ 0.75-0.85) across k in {2, 3, 4} numbers!
  - RLVR must discover goal-directed arithmetic planning purely from the 0.00%-FP binary verifier.

Arms (STRICTLY matched total rollout budget = total_groups x G completions):
  1. uniform_grpo : Standard DeepSeek-R1-Zero batched GRPO.
  2. dapo_grpo    : Faithful ByteDance DAPO (Dynamic Sampling + Clip-Higher + gentle KL).
  3. pre_dapo     : Ablation 1 - Zero-Rollout Direct-Learnability Probing ("Pre-DAPO") ONLY.
  4. free_re_dapo : Ablation 2 - Uniform prompts + KL-Guarded Off-Policy Verified Consolidation
                    (RFT-KL + True-IS Replay, zero extra rollout tokens!).
  5. focus_r1zero : Full Free-RLVR (Zero-Rollout Pre-DAPO + KL-Guarded Off-Policy Consolidation).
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
import torch.nn as nn
import torch.nn.functional as F

SCRATCH_DIR = str(Path(__file__).resolve().parent)
if SCRATCH_DIR not in sys.path:
    sys.path.insert(0, SCRATCH_DIR)

from llm_countdown_rlvr import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    CausalTransformerLM,
    DirectLearnabilityProbe,
    decode_ids,
    encode_str,
    grpo_update_on_batch,
    make_countdown,
    verify_countdown,
)

ARMS = (
    "uniform_grpo",
    "dapo_grpo",
    "pre_dapo",
    "free_re_dapo",
    "focus_r1zero",
    "free_re_grpo",
    "unconstrained_rft_dapo",
)


def make_random_valid_cot(nums: list[int], rng: random.Random) -> str:
    """Generate a random mathematically valid Countdown derivation for `nums` (ignoring target)."""
    pool = list(nums)
    steps = []
    for _ in range(len(nums) - 1):
        i, j = rng.sample(range(len(pool)), 2)
        a, b = pool[i], pool[j]
        if i > j:
            pool.pop(i)
            pool.pop(j)
        else:
            pool.pop(j)
            pool.pop(i)
        cands = []
        if a + b <= 99:
            cands.append((a, "+", b, a + b))
        if a >= b:
            cands.append((a, "-", b, a - b))
        else:
            cands.append((b, "-", a, b - a))
        if a * b <= 99 and a > 1 and b > 1:
            cands.append((a, "*", b, a * b))
        if not cands:
            cands.append((a, "+", b, min(99, a + b)))
        x, op, y, res = rng.choice(cands)
        steps.append(f"{x}{op}{y}={res}")
        pool.append(res)
    return ";".join(steps)


def train_r1zero_base(seed: int, n_steps: int = 700, batch_size: int = 64, cache_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Train (or load cached) syntax-fluent R1-Zero base Transformer on k in {2, 3, 4}."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"r1zero_cd_s{seed}_n{n_steps}.npz"
        if cpath.exists():
            data = np.load(cpath)
            return {k: data[k].copy() for k in data.files}
    torch.set_num_threads(2)
    rng = random.Random(seed * 37 + 11)
    torch.manual_seed(seed * 37 + 11)
    model = CausalTransformerLM()
    base_lr = 4e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

    for step in range(1, n_steps + 1):
        if step <= 40:
            lr = base_lr * (step / 40.0)
        else:
            prog = (step - 40) / max(1, n_steps - 40)
            lr = 4e-4 + 0.5 * (base_lr - 4e-4) * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr

        seqs, masks = [], []
        for _ in range(batch_size):
            k = rng.choices([2, 3, 4], weights=[0.30, 0.40, 0.30])[0]
            prob = make_countdown(k, rng)
            # 85% random valid arithmetic derivation (syntax/math fluency WITHOUT goal-directed planning!)
            # 15% target-reaching demo so base LM knows target matters.
            cot = prob["cot"] if rng.random() < 0.15 else make_random_valid_cot(prob["nums"], rng)
            p_ids = [BOS_ID] + encode_str(prob["prompt"])
            c_ids = encode_str(cot) + [EOS_ID]
            full = p_ids + c_ids
            m = [0] * (len(p_ids) - 1) + [1] * len(c_ids)
            seqs.append(full)
            masks.append(m)
        max_l = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_l), PAD_ID, dtype=torch.long)
        w = torch.zeros((len(seqs), max_l - 1), dtype=torch.float32)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            w[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
        logits = model(x[:, :-1])
        targets = x[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none").reshape(w.shape)
        loss = (ce * w).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    if cache_dir is not None:
        np.savez(cache_dir / f"r1zero_cd_s{seed}_n{n_steps}.npz", **out)
    return out


def make_r1zero_eval_sets() -> dict[str, list[dict]]:
    eval_rng = random.Random(66666)
    return {
        "k2": [make_countdown(2, eval_rng) for _ in range(60)],
        "k3": [make_countdown(3, eval_rng) for _ in range(100)],
        "k4": [make_countdown(4, eval_rng) for _ in range(100)],
    }


def evaluate_r1zero(model: CausalTransformerLM, eval_sets: dict[str, list[dict]]) -> dict[str, float]:
    out = {}
    model.eval()
    with torch.no_grad():
        for name, probs in eval_sets.items():
            ok = 0
            for p in probs:
                seq, plen = model.generate_batch(encode_str(p["prompt"]), n_samples=1, max_new=36, greedy=True)
                gen = decode_ids(seq[0, plen:].tolist())
                ok += int(verify_countdown(p["nums"], p["target"], gen))
            out[name] = ok / max(len(probs), 1)
    model.train()
    out["mean_k2_4"] = float(np.mean([out["k2"], out["k3"], out["k4"]]))
    out["hard_k3_4"] = float(np.mean([out["k3"], out["k4"]]))
    return out


def kl_guarded_verified_consolidation(
    model: CausalTransformerLM,
    opt: torch.optim.Optimizer,
    win_buf: list[tuple[torch.Tensor, int, float]],
    np_rng: np.random.Generator,
    batch_k: int = 12,
    n_steps: int = 6,
    kl_cap: float = 0.03,
    unconstrained: bool = False,
) -> int:
    """Zero-rollout KL-guarded clipped consolidation on verified R1-Zero discoveries."""
    snap = copy.deepcopy(model)
    for p_ in snap.parameters():
        p_.requires_grad_(False)
    weights = np.array([x[2] for x in win_buf], dtype=np.float64)
    weights /= weights.sum()
    done = 0
    for _ in range(n_steps):
        idxs = np_rng.choice(len(win_buf), size=min(batch_k, len(win_buf)), replace=True, p=weights)
        opt.zero_grad()
        tot_loss = torch.tensor(0.0)
        tot_kl = 0.0
        for ii in idxs:
            w_seq, w_plen, _ = win_buf[int(ii)]
            x, y = w_seq[:, :-1], w_seq[:, 1:]
            cm = torch.zeros_like(y, dtype=torch.float32)
            cm[:, w_plen - 1 :] = (y[:, w_plen - 1 :] != PAD_ID).float()
            tc = cm.sum().clamp_min(1.0)
            with torch.no_grad():
                slp_all = F.log_softmax(snap(x), dim=-1)
                sp = slp_all.exp()
                s_act_lp = slp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            lp_all = F.log_softmax(model(x), dim=-1)
            act_lp = lp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            kl_s = ((sp * (slp_all - lp_all)).sum(-1) * cm).sum() / tc
            tot_kl += float(kl_s.detach()) / len(idxs)
            if unconstrained:
                # Ablation: naive unconstrained RFT/NLL replay without clip or KL trust region
                pg_w = -(act_lp * cm).sum() / tc
                tot_loss = tot_loss + (0.75 * pg_w) / len(idxs)
            else:
                pg_w = -(torch.clamp(act_lp - s_act_lp, max=0.50) * cm).sum() / tc
                tot_loss = tot_loss + (0.75 * pg_w + 0.30 * kl_s) / len(idxs)
        if (not unconstrained) and tot_kl > kl_cap:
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

    uses_predapo = arm in ("pre_dapo", "focus_r1zero")
    uses_free_re = arm in ("free_re_dapo", "focus_r1zero", "free_re_grpo", "unconstrained_rft_dapo")
    uses_dapo_batch = arm in ("dapo_grpo", "pre_dapo", "free_re_dapo", "focus_r1zero", "unconstrained_rft_dapo")
    is_unconstrained = arm == "unconstrained_rft_dapo"

    pool_embs = None
    probe = None
    if uses_predapo:
        chunks = []
        for i in range(0, len(train_pool), 128):
            chunks.append(ref_model.encode_prompts_rich([p["prompt"] for p in train_pool[i : i + 128]]))
        pool_embs = np.concatenate(chunks, axis=0)
        probe = DirectLearnabilityProbe(dim=pool_embs.shape[1], steer_prob=0.70)

    win_buf: list[tuple[torch.Tensor, int, float]] = []
    pending_batch: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]] = []

    t0 = time.monotonic()
    groups_spent = 0
    nonzero_groups = 0
    opt_steps = 0
    rft_steps = 0
    ckpts: dict[str, dict[str, float]] = {}
    ckpt_marks = {int(total_groups * f): f"p{int(f * 100)}" for f in (0.25, 0.50, 0.75)}

    while groups_spent < total_groups:
        prog = groups_spent / max(1, total_groups)
        opt.param_groups[0]["lr"] = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        if uses_predapo:
            pidx = probe.pick_from_pool(len(train_pool), pool_embs, np_rng, n_cand=64)
        else:
            pidx = int(np_rng.integers(len(train_pool)))
        prob = train_pool[pidx]

        seq, plen = model.generate_batch(encode_str(prob["prompt"]), n_samples=group_size, max_new=36, temp=1.0)
        groups_spent += 1
        rewards = np.array(
            [
                1.0 if verify_countdown(prob["nums"], prob["target"], decode_ids(seq[i, plen:].tolist())) else 0.0
                for i in range(group_size)
            ],
            dtype=np.float32,
        )
        pr = float(rewards.mean())
        is_useful = 0.0 < pr < 1.0
        if is_useful:
            nonzero_groups += 1
        if uses_predapo:
            probe.add(pool_embs[pidx], pr)

        gen_lp = None
        if is_useful:
            with torch.no_grad():
                x, y = seq[:, :-1], seq[:, 1:]
                gen_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()
        if uses_free_re and 0.0 < pr <= 0.75:
            pri = float((1.0 - pr) ** 2.0 + 0.10)
            for wi in [i for i in range(group_size) if rewards[i] > 0.5][:2]:
                win_buf.append((seq[wi : wi + 1].detach().clone(), plen, pri))
            while len(win_buf) > 400:
                win_buf.pop(0)

        if uses_dapo_batch:
            if is_useful:
                pending_batch.append((seq, plen, rewards, gen_lp))
            if len(pending_batch) >= batch_prompts or groups_spent == total_groups:
                if pending_batch:
                    grpo_update_on_batch(
                        model, ref_model, opt, pending_batch, kl_coef=0.01, eps_low=0.2, eps_high=0.28, epochs=2
                    )
                    opt_steps += 1
                    pending_batch = []
                    if uses_free_re and len(win_buf) >= 16:
                        rft_steps += kl_guarded_verified_consolidation(
                            model, opt, win_buf, np_rng, batch_k=12, n_steps=6, kl_cap=0.03, unconstrained=is_unconstrained
                        )
        else:
            if is_useful:
                pending_batch.append((seq, plen, rewards, gen_lp))
            if (groups_spent % batch_prompts == 0) or groups_spent == total_groups:
                if pending_batch:
                    grpo_update_on_batch(
                        model, ref_model, opt, pending_batch, kl_coef=0.02, eps_low=0.2, eps_high=0.2, epochs=2
                    )
                    opt_steps += 1
                    pending_batch = []
                    if uses_free_re and len(win_buf) >= 16 and (opt_steps % 2 == 0):
                        rft_steps += kl_guarded_verified_consolidation(
                            model, opt, win_buf, np_rng, batch_k=12, n_steps=6, kl_cap=0.03
                        )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_r1zero(model, eval_sets)

    ev = evaluate_r1zero(model, eval_sets)
    elapsed = round(time.monotonic() - t0, 2)
    row = {
        "env": "r1zero_countdown",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "base_mean": round(base_ev["mean_k2_4"], 4),
        "mean_k2_4": round(ev["mean_k2_4"], 4),
        "hard_k3_4": round(ev["hard_k3_4"], 4),
        "gain_mean": round(ev["mean_k2_4"] - base_ev["mean_k2_4"], 4),
        "k2": round(ev["k2"], 4),
        "k3": round(ev["k3"], 4),
        "k4": round(ev["k4"], 4),
    }
    for tag in ("p25", "p50", "p75"):
        c = ckpts.get(tag, {})
        row[f"{tag}_mean"] = round(c.get("mean_k2_4", 0.0), 4)
        row[f"{tag}_hard"] = round(c.get("hard_k3_4", 0.0), 4)
    row["elapsed"] = elapsed
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[401, 402, 403, 404, 405, 406])
    ap.add_argument("--groups", type=int, default=1600)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-steps", type=int, default=700)
    ap.add_argument("--cache-dir", type=Path, default=Path(SCRATCH_DIR) / "sft_cache")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base_states = {s: train_r1zero_base(s, n_steps=args.base_steps, cache_dir=args.cache_dir) for s in args.seeds}

    m0 = CausalTransformerLM()
    m0.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_states[args.seeds[0]].items()})
    ev_std = evaluate_r1zero(m0, make_r1zero_eval_sets())
    rng_p8 = random.Random(42)
    p8_str = []
    m0.eval()
    with torch.no_grad():
        for k in (2, 3, 4):
            ps = [make_countdown(k, rng_p8) for _ in range(30)]
            hits, us = [], []
            for p in ps:
                seq, plen = m0.generate_batch(encode_str(p["prompt"]), n_samples=8, max_new=36, temp=1.0)
                rs = [1.0 if verify_countdown(p["nums"], p["target"], decode_ids(seq[i, plen:].tolist())) else 0.0 for i in range(8)]
                hits.append(float(max(rs) > 0.5))
                us.append(float(0.0 < np.mean(rs) < 1.0))
            p8_str.append(f"k{k}:p1={ev_std[f'k{k}']:.2f}/p8={np.mean(hits):.2f}/u={np.mean(us):.2f}")
    print("R1-Zero Base LM:", " | ".join(p8_str), flush=True)
    print(f"R1-Zero Base summary (seed {args.seeds[0]}): mean_k2_4={ev_std['mean_k2_4']:.3f} hard_k3_4={ev_std['hard_k3_4']:.3f}", flush=True)
    if args.calibrate_only:
        return

    assert args.out is not None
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
            print(
                f"[{idx}/{len(jobs)}] r1zero {r['arm']:13s} seed={r['seed']} "
                f"({r['elapsed']}s useful={r['useful_frac']:.2f} steps={r['opt_steps']} "
                f"mean={r['mean_k2_4']:.3f} ({r['gain_mean']:+.3f}) hard={r['hard_k3_4']:.3f} "
                f"[k2={r['k2']:.2f} k3={r['k3']:.2f} k4={r['k4']:.2f}] | p50={r['p50_mean']:.3f})",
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
