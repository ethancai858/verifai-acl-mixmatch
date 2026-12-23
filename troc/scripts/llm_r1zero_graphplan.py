"""DeepSeek-R1-Zero Multi-Hop Directed Graph Planning RLVR Benchmark (GraphPlan-RLVR).

Second completely independent autoregressive LLM RLVR domain using the EXACT SAME
4-layer RoPE Causal Transformer, EXACT SAME DirectLearnabilityProbe (Pre-DAPO), and
EXACT SAME KL-Guarded Verified-Discovery Consolidation (focus_r1zero) with ZERO
hyperparameter changes and ZERO domain-specific features!

Task (GraphPlan):
  Given a shuffled directed graph on nodes 0..9 and a (start, goal) query with shortest-path
  distance L in {2, 3, 4}:
    Prompt: "0>3,3>7,7>2,0>5,5>1,1>8,3>4,4>9|0?2"
    Output: "0-3-7-2"
  Exact 0.00%-FP symbolic verifier checks that every edge (u, v) in the output path exists in
  the prompt graph, starts at `start`, and terminates at `goal`.

Base LM (R1-Zero syntax-only pretraining):
  Trained for 700 steps on 85% random valid directed walks from `start` + 15% goal-reaching
  paths, so the Base LM is fluent at graph-edge traversal syntax while starting at low
  goal-reaching accuracy (~0.15-0.25) with massive RLVR search/planning headroom!
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from collections import deque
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
    CausalTransformerLM,
    DirectLearnabilityProbe,
    grpo_update_on_batch,
)
from llm_r1zero_countdown import kl_guarded_verified_consolidation

ARMS = ("uniform_grpo", "dapo_grpo", "pre_dapo", "free_re_dapo", "focus_r1zero")

GP_TOKENS = ["<PAD>", "<BOS>", "<EOS>"] + list("0123456789>,-|?")
GP_STOI = {t: i for i, t in enumerate(GP_TOKENS)}
GP_ITOS = {i: t for i, t in enumerate(GP_TOKENS)}
GP_PAD, GP_BOS, GP_EOS = 0, 1, 2
GP_VOCAB = len(GP_TOKENS)


def gp_encode(s: str) -> list[int]:
    return [GP_STOI[ch] for ch in s]


def gp_decode(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == GP_EOS:
            break
        if i in (GP_PAD, GP_BOS):
            continue
        out.append(GP_ITOS[i])
    return "".join(out)


def _bfs_dist(adj: dict[int, list[int]], src: int, dst: int) -> int:
    q = deque([(src, 0)])
    seen = {src}
    while q:
        u, d = q.popleft()
        if u == dst:
            return d
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return -1


def make_graph_problem(path_len: int, rng: random.Random) -> dict:
    """Generate a directed 8-node graph with exact shortest-path length `path_len` in {2,3,4}."""
    nodes = list(range(8))
    rng.shuffle(nodes)
    backbone = nodes[: path_len + 1]
    start, goal = backbone[0], backbone[-1]
    edges: set[tuple[int, int]] = set()
    adj: dict[int, list[int]] = {u: [] for u in range(8)}
    for i in range(path_len):
        u, v = backbone[i], backbone[i + 1]
        edges.add((u, v))
        adj[u].append(v)

    # Add 5-7 distractor directed edges (branching factor ~2) without creating shortcuts < path_len
    n_dist = rng.randint(5, 7)
    tries = 0
    while len(edges) < path_len + n_dist and tries < 100:
        tries += 1
        u, v = rng.sample(range(8), 2)
        if (u, v) in edges or u == goal:
            continue
        adj[u].append(v)
        if _bfs_dist(adj, start, goal) == path_len:
            edges.add((u, v))
        else:
            adj[u].pop()

    edge_list = list(edges)
    rng.shuffle(edge_list)
    prompt = ",".join(f"{u}>{v}" for u, v in edge_list) + f"|{start}?{goal}"
    gold = "-".join(str(x) for x in backbone)
    return {
        "edges": edges,
        "adj": adj,
        "start": start,
        "goal": goal,
        "L": path_len,
        "prompt": prompt,
        "gold": gold,
    }


def make_random_walk(prob: dict, rng: random.Random) -> str:
    """Generate a random valid directed walk starting from `start` of length 2..4."""
    cur = prob["start"]
    path = [cur]
    max_steps = rng.randint(2, 4)
    for _ in range(max_steps):
        nbrs = prob["adj"].get(cur, [])
        if not nbrs:
            break
        cur = rng.choice(nbrs)
        path.append(cur)
        if cur == prob["goal"]:
            break
    return "-".join(str(x) for x in path)


def verify_graph_path(edges: set[tuple[int, int]], start: int, goal: int, gen_str: str) -> bool:
    parts = gen_str.strip().split("-")
    if len(parts) < 2 or len(parts) > 9:
        return False
    if not all(p.isdigit() for p in parts):
        return False
    nodes = [int(p) for p in parts]
    if nodes[0] != start or nodes[-1] != goal:
        return False
    for i in range(len(nodes) - 1):
        if (nodes[i], nodes[i + 1]) not in edges:
            return False
    return True


class GraphLM(CausalTransformerLM):
    def __init__(self):
        super().__init__(vocab_size=GP_VOCAB, d_model=96, n_head=4, n_layer=4, max_len=128)

    @torch.no_grad()
    def encode_prompts_rich(self, prompts: list[str]) -> np.ndarray:
        seqs = [[GP_BOS] + gp_encode(p) for p in prompts]
        max_l = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_l), GP_PAD, dtype=torch.long)
        lens = []
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            lens.append(len(s))
        h = self.hidden_states(x)
        feats = []
        for i, ln in enumerate(lens):
            hi = h[i, :ln]
            h_last = hi[-1]
            h_mean = hi.mean(dim=0)
            h_std = hi.std(dim=0, unbiased=False)
            h_last = h_last / (h_last.norm() + 1e-6)
            h_mean = h_mean / (h_mean.norm() + 1e-6)
            h_std = h_std / (h_std.norm() + 1e-6)
            lf = torch.tensor([ln / 70.0], dtype=torch.float32)
            feats.append(torch.cat([h_last, h_mean, h_std, lf]).numpy())
        return np.stack(feats).astype(np.float32)

    @torch.no_grad()
    def generate_batch(self, prompt_ids: list[int], n_samples: int, max_new: int = 16, temp: float = 1.0, greedy: bool = False):
        seq = torch.tensor([GP_BOS] + prompt_ids, dtype=torch.long).unsqueeze(0).repeat(n_samples, 1)
        prompt_len = seq.shape[1]
        finished = torch.zeros(n_samples, dtype=torch.bool)
        for _ in range(max_new):
            if seq.shape[1] >= self.max_len:
                break
            logits = self.forward(seq)[:, -1, :]
            if greedy:
                nxt = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temp, dim=-1)
                nxt = torch.multinomial(probs, 1).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, GP_PAD), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == GP_EOS
            if finished.all():
                break
        return seq, prompt_len


def train_graph_base(seed: int, n_steps: int = 700, batch_size: int = 64, cache_dir: Path | None = None) -> dict[str, np.ndarray]:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"r1zero_gp2_s{seed}_n{n_steps}.npz"
        if cpath.exists():
            data = np.load(cpath)
            return {k: data[k].copy() for k in data.files}
    torch.set_num_threads(2)
    rng = random.Random(seed * 41 + 19)
    torch.manual_seed(seed * 41 + 19)
    model = GraphLM()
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
            L = rng.choices([2, 3, 4], weights=[0.30, 0.40, 0.30])[0]
            prob = make_graph_problem(L, rng)
            path_str = prob["gold"] if rng.random() < 0.15 else make_random_walk(prob, rng)
            p_ids = [GP_BOS] + gp_encode(prob["prompt"])
            c_ids = gp_encode(path_str) + [GP_EOS]
            full = p_ids + c_ids
            m = [0] * (len(p_ids) - 1) + [1] * len(c_ids)
            seqs.append(full)
            masks.append(m)
        max_l = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_l), GP_PAD, dtype=torch.long)
        w = torch.zeros((len(seqs), max_l - 1), dtype=torch.float32)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            w[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
        logits = model(x[:, :-1])
        targets = x[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, GP_VOCAB), targets.reshape(-1), reduction="none").reshape(w.shape)
        loss = (ce * w).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    if cache_dir is not None:
        np.savez(cache_dir / f"r1zero_gp2_s{seed}_n{n_steps}.npz", **out)
    return out


def make_gp_eval_sets() -> dict[str, list[dict]]:
    eval_rng = random.Random(88888)
    return {
        "L2": [make_graph_problem(2, eval_rng) for _ in range(60)],
        "L3": [make_graph_problem(3, eval_rng) for _ in range(100)],
        "L4": [make_graph_problem(4, eval_rng) for _ in range(100)],
    }


def evaluate_gp(model: GraphLM, eval_sets: dict[str, list[dict]]) -> dict[str, float]:
    out = {}
    model.eval()
    with torch.no_grad():
        for name, probs in eval_sets.items():
            ok = 0
            for p in probs:
                seq, plen = model.generate_batch(gp_encode(p["prompt"]), n_samples=1, max_new=16, greedy=True)
                gen = gp_decode(seq[0, plen:].tolist())
                ok += int(verify_graph_path(p["edges"], p["start"], p["goal"], gen))
            out[name] = ok / max(len(probs), 1)
    model.train()
    out["mean_L2_4"] = float(np.mean([out["L2"], out["L3"], out["L4"]]))
    out["hard_L3_4"] = float(np.mean([out["L3"], out["L4"]]))
    return out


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

    uses_predapo = arm in ("pre_dapo", "focus_r1zero")
    uses_free_re = arm in ("free_re_dapo", "focus_r1zero")
    uses_dapo_batch = arm in ("dapo_grpo", "pre_dapo", "free_re_dapo", "focus_r1zero")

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

        seq, plen = model.generate_batch(gp_encode(prob["prompt"]), n_samples=group_size, max_new=16, temp=1.0)
        groups_spent += 1
        rewards = np.array(
            [
                1.0 if verify_graph_path(prob["edges"], prob["start"], prob["goal"], gp_decode(seq[i, plen:].tolist())) else 0.0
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
                            model, opt, win_buf, np_rng, batch_k=12, n_steps=6, kl_cap=0.03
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

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_gp(model, eval_sets)

    ev = evaluate_gp(model, eval_sets)
    elapsed = round(time.monotonic() - t0, 2)
    row = {
        "env": "r1zero_graphplan",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "base_mean": round(base_ev["mean_L2_4"], 4),
        "mean_L2_4": round(ev["mean_L2_4"], 4),
        "hard_L3_4": round(ev["hard_L3_4"], 4),
        "gain_mean": round(ev["mean_L2_4"] - base_ev["mean_L2_4"], 4),
        "L2": round(ev["L2"], 4),
        "L3": round(ev["L3"], 4),
        "L4": round(ev["L4"], 4),
    }
    for tag in ("p25", "p50", "p75"):
        c = ckpts.get(tag, {})
        row[f"{tag}_mean"] = round(c.get("mean_L2_4", 0.0), 4)
        row[f"{tag}_hard"] = round(c.get("hard_L3_4", 0.0), 4)
    row["elapsed"] = elapsed
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503, 504, 505, 506])
    ap.add_argument("--groups", type=int, default=1600)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-steps", type=int, default=700)
    ap.add_argument("--cache-dir", type=Path, default=Path(SCRATCH_DIR) / "sft_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base_states = {s: train_graph_base(s, n_steps=args.base_steps, cache_dir=args.cache_dir) for s in args.seeds}

    m0 = GraphLM()
    m0.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in base_states[args.seeds[0]].items()})
    ev_std = evaluate_gp(m0, make_gp_eval_sets())
    rng_p8 = random.Random(42)
    p8_str = []
    m0.eval()
    with torch.no_grad():
        for L in (2, 3, 4):
            ps = [make_graph_problem(L, rng_p8) for _ in range(30)]
            hits, us = [], []
            for p in ps:
                seq, plen = m0.generate_batch(gp_encode(p["prompt"]), n_samples=8, max_new=16, temp=1.0)
                rs = [1.0 if verify_graph_path(p["edges"], p["start"], p["goal"], gp_decode(seq[i, plen:].tolist())) else 0.0 for i in range(8)]
                hits.append(float(max(rs) > 0.5))
                us.append(float(0.0 < np.mean(rs) < 1.0))
            p8_str.append(f"L{L}:p1={ev_std[f'L{L}']:.2f}/p8={np.mean(hits):.2f}/u={np.mean(us):.2f}")
    print("R1-Zero GraphPlan Base:", " | ".join(p8_str), flush=True)
    print(f"R1-Zero GraphPlan summary (seed {args.seeds[0]}): mean={ev_std['mean_L2_4']:.3f} hard={ev_std['hard_L3_4']:.3f}", flush=True)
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
                f"[{idx}/{len(jobs)}] graphplan {r['arm']:13s} seed={r['seed']} "
                f"({r['elapsed']}s useful={r['useful_frac']:.2f} steps={r['opt_steps']} "
                f"mean={r['mean_L2_4']:.3f} ({r['gain_mean']:+.3f}) hard={r['hard_L3_4']:.3f} "
                f"[L2={r['L2']:.2f} L3={r['L3']:.2f} L4={r['L4']:.2f}] | p50={r['p50_mean']:.3f})",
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
