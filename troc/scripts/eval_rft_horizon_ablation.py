"""Long-horizon (3,200 groups) separation test: TROC-V (free_re_dapo) vs Unconstrained RFT Replay.

Measures pass@1 (greedy), pass@8 (sampling diversity at temp=1.0), hard k=3,4 pass@1 and pass@8,
and next-token entropy at 25%, 50%, 75%, and 100% of a 2x training horizon (3,200 groups x 8)
to test whether the moving-snapshot KL cap + upper log-ratio clip prevents late-stage entropy
drop and preserves multi-sample exploration (pass@8).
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from llm_countdown_rlvr import (
    CausalTransformerLM,
    decode_ids,
    encode_str,
    grpo_update_on_batch,
    make_countdown,
    verify_countdown,
)
from llm_r1zero_countdown import (
    kl_guarded_verified_consolidation,
    make_r1zero_eval_sets,
    train_r1zero_base,
)

ARMS = ("free_re_dapo", "unconstrained_rft_dapo")


def eval_pass1_pass8_entropy(model: CausalTransformerLM, eval_sets: dict[str, list[dict]], n_p8: int = 40) -> dict[str, float]:
    """Evaluate greedy pass@1 (all eval prompts), sampled pass@8 (n_p8 per k), and mean token entropy."""
    model.eval()
    out: dict[str, float] = {}
    ent_vals: list[float] = []
    with torch.no_grad():
        for name, probs in eval_sets.items():
            ok1 = 0
            for p in probs:
                seq, plen = model.generate_batch(encode_str(p["prompt"]), n_samples=1, max_new=36, greedy=True)
                ok1 += int(verify_countdown(p["nums"], p["target"], decode_ids(seq[0, plen:].tolist())))
            out[f"{name}_p1"] = ok1 / max(len(probs), 1)

            ok8 = 0
            for p in probs[:n_p8]:
                seq, plen = model.generate_batch(encode_str(p["prompt"]), n_samples=8, max_new=36, temp=1.0)
                wins = [verify_countdown(p["nums"], p["target"], decode_ids(seq[i, plen:].tolist())) for i in range(8)]
                ok8 += int(any(wins))
                # Measure next-token policy entropy on generated completion tokens
                x = seq[:1, :-1]
                logits = model(x)[:, plen - 1 :, :]
                lp = F.log_softmax(logits, dim=-1)
                ent = -(lp.exp() * lp).sum(-1).mean()
                ent_vals.append(float(ent.item()))
            out[f"{name}_p8"] = ok8 / max(min(len(probs), n_p8), 1)
    model.train()
    out["mean_p1"] = float(np.mean([out["k2_p1"], out["k3_p1"], out["k4_p1"]]))
    out["hard_p1"] = float(np.mean([out["k3_p1"], out["k4_p1"]]))
    out["mean_p8"] = float(np.mean([out["k2_p8"], out["k3_p8"], out["k4_p8"]]))
    out["hard_p8"] = float(np.mean([out["k3_p8"], out["k4_p8"]]))
    out["entropy"] = float(np.mean(ent_vals)) if ent_vals else 0.0
    return out


def run_one(job):
    arm, seed, total_groups, group_size, batch_prompts, lr, rft_n_steps, base_np = job
    torch.set_num_threads(1)
    rng = random.Random(seed * 1009 + 3)
    np_rng = np.random.default_rng(seed * 1009 + 13)
    torch.manual_seed(seed)

    eval_sets = make_r1zero_eval_sets()
    train_pool = [make_countdown(rng.choice([2, 3, 4]), rng) for _ in range(3600)]

    model = CausalTransformerLM()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_np.items()})
    ref_model = copy.deepcopy(model)
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    is_unconstrained = arm == "unconstrained_rft_dapo"
    win_buf: list[tuple[torch.Tensor, int, float]] = []
    pending_batch: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]] = []

    t0 = time.monotonic()
    groups_spent = 0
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
        rewards = np.array(
            [
                1.0 if verify_countdown(prob["nums"], prob["target"], decode_ids(seq[i, plen:].tolist())) else 0.0
                for i in range(group_size)
            ],
            dtype=np.float32,
        )
        pr = float(rewards.mean())
        is_useful = 0.0 < pr < 1.0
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

        if is_useful:
            pending_batch.append((seq, plen, rewards, gen_lp))
        if (len(pending_batch) >= batch_prompts or groups_spent == total_groups) and pending_batch:
            grpo_update_on_batch(
                model, ref_model, opt, pending_batch, kl_coef=0.01, eps_low=0.2, eps_high=0.28, epochs=2
            )
            opt_steps += 1
            pending_batch = []
            if len(win_buf) >= 16:
                rft_steps += kl_guarded_verified_consolidation(
                    model, opt, win_buf, np_rng, batch_k=12, n_steps=rft_n_steps, kl_cap=0.03, unconstrained=is_unconstrained
                )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = eval_pass1_pass8_entropy(model, eval_sets)

    ev = eval_pass1_pass8_entropy(model, eval_sets)
    p50 = ckpts.get("p50", {})
    return {
        "env": "r1zero_countdown_long",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "p50_mean_p1": round(p50.get("mean_p1", 0.0), 4),
        "p50_mean_p8": round(p50.get("mean_p8", 0.0), 4),
        "p50_entropy": round(p50.get("entropy", 0.0), 4),
        "mean_p1": round(ev["mean_p1"], 4),
        "hard_p1": round(ev["hard_p1"], 4),
        "mean_p8": round(ev["mean_p8"], 4),
        "hard_p8": round(ev["hard_p8"], 4),
        "entropy": round(ev["entropy"], 4),
        "elapsed": round(time.monotonic() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[402, 403, 404, 405, 406, 407])
    ap.add_argument("--groups", type=int, default=3200)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rft-steps", type=int, default=6)
    ap.add_argument("--base-steps", type=int, default=700)
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR.parent / ".sft_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_states = {s: train_r1zero_base(s, n_steps=args.base_steps, cache_dir=args.cache_dir) for s in args.seeds}
    jobs = [
        (arm, seed, args.groups, args.group_size, args.batch_prompts, args.lr, args.rft_steps, base_states[seed])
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
                f"[{idx}/{len(jobs)}] {r['arm']:22s} s={r['seed']} "
                f"p1={r['mean_p1']:.3f} hard_p1={r['hard_p1']:.3f} "
                f"p8={r['mean_p8']:.3f} hard_p8={r['hard_p8']:.3f} "
                f"ent={r['entropy']:.3f} ({r['elapsed']}s)",
                flush=True,
            )
    print(f"Saved {len(rows)} rows to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
