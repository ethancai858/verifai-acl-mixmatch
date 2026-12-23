"""VerifAI x TROC-V Study on DeepSeek-R1-Zero Countdown RLVR.

Evaluates 4 distinct ways of incorporating VerifAI FeatureSamplers (Halton, Cross-Entropy
failure mining, Cross-Entropy ZPD learnability mining, and post-training adversarial
falsification audit) over a 4D Countdown prompt feature space:
  (k in {2,3,4}, target_frac in [0,1], max_num_frac in [0,1], spread_frac in [0,1])

Arms (matched total rollout budget = 1,600 groups x 8 completions):
  1. dapo_grpo            : Standard DAPO baseline (uniform prompts, no consolidation).
  2. troc_v_uniform       : TROC-V (free_re_dapo) with 100% uniform prompts.
  3. troc_v_verifai_halton: TROC-V with VerifAI Halton low-discrepancy prompt coverage.
  4. troc_v_verifai_ce_fail: TROC-V with 70% uniform + 30% VerifAI-CE adversarial failure mining.
  5. troc_v_verifai_ce_zpd : TROC-V with 70% uniform + 30% VerifAI-CE ZPD learnability mining.

After training, every model is audited by a fresh VerifAI Cross-Entropy falsifier (60 iters)
over the same 4D prompt feature space to measure adversarial failure rate and expose which
problem features trigger failures.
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
from dotmap import DotMap
from scipy.stats import rankdata
from verifai.features.features import Box, DiscreteBox, Feature, FeatureSpace
from verifai.samplers.feature_sampler import FeatureSampler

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
    evaluate_r1zero,
    kl_guarded_verified_consolidation,
    make_r1zero_eval_sets,
    train_r1zero_base,
)

ARMS = (
    "dapo_grpo",
    "troc_v_uniform",
    "troc_v_verifai_halton",
    "troc_v_verifai_ce_fail",
    "troc_v_verifai_ce_zpd",
)


def prompt_raw_vec(prob: dict) -> np.ndarray:
    """Raw 3D problem features: (target, max_num, num_spread)."""
    nums = prob["nums"]
    return np.array([float(prob["target"]), float(max(nums)), float(max(nums) - min(nums))], dtype=np.float32)


def build_by_k(pool: list[dict]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build per-k empirical-quantile CDF features in [0, 1]^3 so VerifAI's Box([0,1]^3) is margin-uniform."""
    by_k: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in (2, 3, 4):
        idxs = np.array([i for i, p in enumerate(pool) if len(p["nums"]) == k], dtype=np.int64)
        raw = np.stack([prompt_raw_vec(pool[int(i)]) for i in idxs], axis=0)
        qfeats = np.zeros_like(raw, dtype=np.float32)
        for d in range(raw.shape[1]):
            qfeats[:, d] = (rankdata(raw[:, d], method="average") - 0.5) / max(len(raw), 1)
        by_k[k] = (idxs, qfeats)
    return by_k


def make_countdown_feature_space() -> FeatureSpace:
    return FeatureSpace(
        {
            "k": Feature(DiscreteBox([2, 4])),
            "target_frac": Feature(Box([0.0, 1.0])),
            "max_num_frac": Feature(Box([0.0, 1.0])),
            "spread_frac": Feature(Box([0.0, 1.0])),
        }
    )


def make_verifai_sampler(kind: str) -> FeatureSampler:
    space = make_countdown_feature_space()
    if kind == "halton":
        return FeatureSampler.haltonSamplerFor(space)
    if kind == "ce":
        params = DotMap(
            alpha=0.85,
            thres=0.0,
            cont=DotMap(buckets=4, dist=None),
            disc=DotMap(dist=None),
        )
        return FeatureSampler.crossEntropySamplerFor(space, params)
    raise ValueError(f"Unknown VerifAI sampler kind: {kind}")


def nearest_prompt_idx(
    sample,
    by_k: dict[int, tuple[np.ndarray, np.ndarray]],
    np_rng: np.random.Generator,
) -> int:
    """Match a VerifAI FeatureSpace point to one of the 3 nearest prompts in the pool for that k."""
    k_val = int(sample.k[0])
    q = np.array([float(sample.target_frac[0]), float(sample.max_num_frac[0]), float(sample.spread_frac[0])], dtype=np.float32)
    idxs, feats = by_k[k_val]
    d2 = ((feats - q) ** 2).sum(axis=1)
    top3 = np.argpartition(d2, min(3, len(d2) - 1))[:3]
    return int(idxs[int(np_rng.choice(top3))])


def run_verifai_falsification_audit(
    model: CausalTransformerLM,
    audit_pool: list[dict],
    audit_by_k: dict[int, tuple[np.ndarray, np.ndarray]],
    seed: int,
    n_iters: int = 60,
) -> dict[str, float]:
    """Point a fresh VerifAI-CE falsifier at a trained model to measure worst-case failure rate and failure features."""
    random.seed(seed * 997 + 17)
    np.random.seed(seed * 997 + 17)
    np_rng = np.random.default_rng(seed * 997 + 23)
    sampler = make_verifai_sampler("ce")

    model.eval()
    fails = 0
    k_counts = {2: 0, 3: 0, 4: 0}
    k_fails = {2: 0, 3: 0, 4: 0}
    fail_feats = []
    feedback = None
    with torch.no_grad():
        for _ in range(n_iters):
            pt = sampler.nextSample(feedback=feedback)
            pidx = nearest_prompt_idx(pt, audit_by_k, np_rng)
            prob = audit_pool[pidx]
            seq, plen = model.generate_batch(encode_str(prob["prompt"]), n_samples=1, max_new=36, greedy=True)
            ok = int(verify_countdown(prob["nums"], prob["target"], decode_ids(seq[0, plen:].tolist())))
            # VerifAI counterexample convention: rho < 0 is a counterexample (failure).
            feedback = float(ok - 0.5)
            k = len(prob["nums"])
            k_counts[k] += 1
            if ok == 0:
                fails += 1
                k_fails[k] += 1
                fail_feats.append(prompt_raw_vec(prob))
    model.train()
    out = {
        "verifai_fail_rate": round(fails / max(n_iters, 1), 4),
        "verifai_k4_share": round(k_counts[4] / max(n_iters, 1), 4),
        "verifai_k3_fail": round(k_fails[3] / max(k_counts[3], 1), 4) if k_counts[3] else 0.0,
        "verifai_k4_fail": round(k_fails[4] / max(k_counts[4], 1), 4) if k_counts[4] else 0.0,
    }
    if fail_feats:
        m = np.mean(fail_feats, axis=0)
        out["ce_fail_target"] = round(float(m[0]), 2)
        out["ce_fail_maxnum"] = round(float(m[1]), 2)
        out["ce_fail_spread"] = round(float(m[2]), 2)
    else:
        out["ce_fail_target"] = 0.0
        out["ce_fail_maxnum"] = 0.0
        out["ce_fail_spread"] = 0.0
    return out


def run_one(job):
    arm, seed, total_groups, group_size, batch_prompts, lr, base_np = job
    torch.set_num_threads(1)
    rng = random.Random(seed * 1009 + 3)
    np_rng = np.random.default_rng(seed * 1009 + 13)
    random.seed(seed * 1009 + 19)
    np.random.seed(seed * 1009 + 19)
    torch.manual_seed(seed)

    eval_sets = make_r1zero_eval_sets()
    train_pool = [make_countdown(rng.choice([2, 3, 4]), rng) for _ in range(3600)]
    train_by_k = build_by_k(train_pool)

    # Separate heldout pool for post-training VerifAI falsification audit.
    audit_rng = random.Random(77777)
    audit_pool = [make_countdown(audit_rng.choice([2, 3, 4]), audit_rng) for _ in range(1800)]
    audit_by_k = build_by_k(audit_pool)

    model = CausalTransformerLM()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_np.items()})
    base_ev = evaluate_r1zero(model, eval_sets)
    ref_model = copy.deepcopy(model)
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    uses_troc = arm != "dapo_grpo"
    vf_sampler = None
    if arm == "troc_v_verifai_halton":
        vf_sampler = make_verifai_sampler("halton")
    elif arm in ("troc_v_verifai_ce_fail", "troc_v_verifai_ce_zpd"):
        vf_sampler = make_verifai_sampler("ce")
    vf_feedback = None

    win_buf: list[tuple[torch.Tensor, int, float]] = []
    pending_batch: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]] = []

    t0 = time.monotonic()
    groups_spent = 0
    nonzero_groups = 0
    opt_steps = 0
    rft_steps = 0
    ckpts: dict[str, dict[str, float]] = {}
    ckpt_marks = {int(total_groups * f): f"p{int(f * 100)}" for f in (0.50,)}

    while groups_spent < total_groups:
        prog = groups_spent / max(1, total_groups)
        opt.param_groups[0]["lr"] = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        used_vf = False
        if arm == "troc_v_verifai_halton":
            pt = vf_sampler.nextSample()
            pidx = nearest_prompt_idx(pt, train_by_k, np_rng)
            used_vf = True
        elif arm in ("troc_v_verifai_ce_fail", "troc_v_verifai_ce_zpd") and np_rng.random() < 0.30:
            pt = vf_sampler.nextSample(feedback=vf_feedback)
            vf_feedback = None
            pidx = nearest_prompt_idx(pt, train_by_k, np_rng)
            used_vf = True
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

        if used_vf and arm == "troc_v_verifai_ce_fail":
            # Focus VerifAI-CE on low-pass-rate failures (counterexample if pr < 0.5).
            vf_feedback = float(pr - 0.5)
        elif used_vf and arm == "troc_v_verifai_ce_zpd":
            # Focus VerifAI-CE on Zone of Proximal Development (0 < pr < 1 -> p*(1-p) > 0.12 -> rho < 0).
            vf_feedback = float(0.12 - pr * (1.0 - pr))

        gen_lp = None
        if is_useful:
            with torch.no_grad():
                x, y = seq[:, :-1], seq[:, 1:]
                gen_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()
        if uses_troc and 0.0 < pr <= 0.75:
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
            if uses_troc and len(win_buf) >= 16:
                rft_steps += kl_guarded_verified_consolidation(
                    model, opt, win_buf, np_rng, batch_k=12, n_steps=6, kl_cap=0.03
                )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_r1zero(model, eval_sets)

    ev = evaluate_r1zero(model, eval_sets)
    audit = run_verifai_falsification_audit(model, audit_pool, audit_by_k, seed=seed, n_iters=60)
    elapsed = round(time.monotonic() - t0, 2)
    row = {
        "env": "r1zero_countdown_verifai",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "base_mean": round(base_ev["mean_k2_4"], 4),
        "p50_mean": round(ckpts.get("p50", {}).get("mean_k2_4", 0.0), 4),
        "mean_k2_4": round(ev["mean_k2_4"], 4),
        "hard_k3_4": round(ev["hard_k3_4"], 4),
        "gain_mean": round(ev["mean_k2_4"] - base_ev["mean_k2_4"], 4),
        "k2": round(ev["k2"], 4),
        "k3": round(ev["k3"], 4),
        "k4": round(ev["k4"], 4),
        **audit,
        "elapsed": elapsed,
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[402, 403, 404, 405])
    ap.add_argument("--groups", type=int, default=1600)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-steps", type=int, default=700)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=SCRIPT_DIR.parent / ".sft_cache",
    )
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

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
            print(
                f"[{idx}/{len(jobs)}] {r['arm']:22s} s={r['seed']} "
                f"mean={r['mean_k2_4']:.3f} hard={r['hard_k3_4']:.3f} p50={r['p50_mean']:.3f} "
                f"u={r['useful_frac']:.2f} vf_fail={r['verifai_fail_rate']:.3f} "
                f"(k4_sh={r['verifai_k4_share']:.2f}, tgt={r['ce_fail_target']:.1f}) ({r['elapsed']}s)",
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
