"""TinyZero-Style Countdown RLVR (GRPO / DAPO) Post-Training Benchmark.

Canonical DeepSeek-R1-Zero / TinyZero verifiable multi-step arithmetic search benchmark
on a genuine 4-layer Llama/Qwen-style RoPE Causal Transformer (RMSNorm + RoPE + Causal SDPA).

Task (Countdown):
  Given k in {2, 3, 4, 5} integers (1..9) and a guaranteed-solvable target T in [1, 99],
  generate a step-by-step arithmetic reduction using each input number exactly once with
  {+, -, *} to reach T:
    Prompt: "3,7,2,5=29?"
    CoT:    "7*5=35;3*2=6;35-6=29"
  Exact symbolic verifier parses every step, enforces exact multiset consumption and exact
  arithmetic, and checks final value == T (0.00% false-positive rate!).

Arms (STRICTLY matched total rollout budget = total_groups x group_size completions):
  1. uniform_grpo   : Standard DeepSeek-R1 batched GRPO over uniform pool (k in {2,3,4,5}).
  2. dapo_grpo      : Faithful DAPO (Dynamic Sampling filling full batches of B=16 mixed groups
                      + Clip-Higher eps_high=0.28 + gentle KL, strictly charged to same budget).
  3. pvl_plr_grpo   : Classic PLR (rank-based replay of prompts scored by group variance p(1-p)).
  4. pre_dapo       : Ablation 1 - Zero-Rollout Direct-Learnability Probing ("Pre-DAPO") ONLY:
                      exact same DAPO update, predicting u_hat(x) = P(0 < p(x) < 1 | h_ref(x))
                      from the base LM's own prefill hidden state before generating a single token.
  5. rft_only_dapo  : Ablation 2 - Uniform prompts + KL-Guarded Verified-Win Hard Consolidation ONLY.
  6. focus_rlvr     : Full unified Free-RLVR (Zero-Rollout Pre-DAPO + KL-Guarded Verified-Win
                      Hard Consolidation, zero extra rollout tokens, zero domain features).
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = (
    "uniform_grpo",
    "dapo_grpo",
    "rft_grpo",
    "rft_dapo",
    "focus_rlvr",
)

TOKENS = ["<PAD>", "<BOS>", "<EOS>"] + list("0123456789+-*=,;?")
STOI = {t: i for i, t in enumerate(TOKENS)}
ITOS = {i: t for i, t in enumerate(TOKENS)}
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
VOCAB_SIZE = len(TOKENS)


def encode_str(s: str) -> list[int]:
    return [STOI[ch] for ch in s]


def decode_ids(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i in (PAD_ID, BOS_ID):
            continue
        out.append(ITOS[i])
    return "".join(out)


def make_countdown(k: int, rng: random.Random) -> dict:
    """Generate a guaranteed-solvable k-number Countdown problem with a valid gold CoT."""
    for _ in range(200):
        nums = [rng.randint(1, 9) for _ in range(k)]
        pool = list(nums)
        steps = []
        ok = True
        for _ in range(k - 1):
            i, j = rng.sample(range(len(pool)), 2)
            a, b = pool[i], pool[j]
            # Remove higher index first
            if i > j:
                pool.pop(i)
                pool.pop(j)
            else:
                pool.pop(j)
                pool.pop(i)
            # Keep intermediate results in clean non-negative 2-digit range [0, 99]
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
                ok = False
                break
            x, op, y, res = rng.choice(cands)
            steps.append(f"{x}{op}{y}={res}")
            pool.append(res)
        if ok and len(pool) == 1 and 1 <= pool[0] <= 99:
            target = pool[0]
            rng.shuffle(nums)
            prompt = ",".join(str(n) for n in nums) + f"={target}?"
            cot = ";".join(steps)
            return {"nums": nums, "target": target, "k": k, "prompt": prompt, "cot": cot}
    # Deterministic fallback
    nums = [2] * k
    return make_countdown(k, rng)


def verify_countdown(nums: list[int], target: int, gen_str: str) -> bool:
    """Exact 0.00%-FP symbolic Countdown verifier."""
    parts = [p.strip() for p in gen_str.split(";") if p.strip()]
    if len(parts) != len(nums) - 1:
        return False
    avail = Counter(nums)
    last_val = None
    for part in parts:
        if "=" not in part:
            return False
        lhs, rhs = part.split("=", 1)
        if not rhs.isdigit():
            return False
        res = int(rhs)
        op_found = None
        for op in ("+", "-", "*"):
            if op in lhs:
                op_found = op
                break
        if op_found is None:
            return False
        a_s, b_s = lhs.split(op_found, 1)
        if not (a_s.isdigit() and b_s.isdigit()):
            return False
        a, b = int(a_s), int(b_s)
        if avail[a] <= 0:
            return False
        avail[a] -= 1
        if avail[b] <= 0:
            return False
        avail[b] -= 1
        calc = a + b if op_found == "+" else (a - b if op_found == "-" else a * b)
        if calc != res:
            return False
        avail[res] += 1
        last_val = res
    return last_val == target


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class RoPECausalBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4, bias=False),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 96,
        n_head: int = 4,
        n_layer: int = 4,
        max_len: int = 128,
    ):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.head_dim = d_model // n_head
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def hidden_states(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hidden_states(idx))

    @torch.no_grad()
    def encode_prompts_rich(self, prompts: list[str]) -> np.ndarray:
        """Zero-rollout, 100% domain-agnostic prompt representation from base LM prefill."""
        seqs = [[BOS_ID] + encode_str(p) for p in prompts]
        max_l = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_l), PAD_ID, dtype=torch.long)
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
            lf = torch.tensor([ln / 20.0], dtype=torch.float32)
            feats.append(torch.cat([h_last, h_mean, h_std, lf]).numpy())
        return np.stack(feats).astype(np.float32)

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids: list[int],
        n_samples: int,
        max_new: int = 44,
        temp: float = 1.0,
        greedy: bool = False,
    ):
        seq = torch.tensor([BOS_ID] + prompt_ids, dtype=torch.long).unsqueeze(0).repeat(n_samples, 1)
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
            nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == EOS_ID
            if finished.all():
                break
        return seq, prompt_len


def train_sft_base(seed: int, n_steps: int = 600, batch_size: int = 64, cache_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Train (or load cached) shared SFT base Transformer for Countdown (k=2..5)."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"sft_cd2_s{seed}_n{n_steps}.npz"
        if cpath.exists():
            data = np.load(cpath)
            return {k: data[k].copy() for k in data.files}
    torch.set_num_threads(2)
    rng = random.Random(seed * 31 + 7)
    torch.manual_seed(seed * 31 + 7)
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
            # Brief SFT weighted toward smaller k=2,3 so base LM knows arithmetic & format
            # while leaving huge planning/search RLVR headroom on k=3,4,5!
            k = rng.choices([2, 3, 4, 5], weights=[0.22, 0.33, 0.30, 0.15])[0]
            prob = make_countdown(k, rng)
            p_ids = [BOS_ID] + encode_str(prob["prompt"])
            c_ids = encode_str(prob["cot"]) + [EOS_ID]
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
        ce = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none", label_smoothing=0.03
        ).reshape(w.shape)
        loss = (ce * w).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    if cache_dir is not None:
        np.savez(cache_dir / f"sft_cd2_s{seed}_n{n_steps}.npz", **out)
    return out


class DirectLearnabilityProbe:
    """Zero-Rollout Direct-Learnability Probe ("Pre-DAPO") over rich LM prompt embeddings."""

    def __init__(self, dim: int, window: int = 640, steer_prob: float = 0.55):
        self.dim = dim
        self.window = window
        self.steer_prob = steer_prob
        self.X = np.zeros((window, dim), dtype=np.float32)
        self.U = np.zeros(window, dtype=np.float32)
        self.P = np.zeros(window, dtype=np.float32)
        self.T = np.zeros(window, dtype=np.int64)
        self.size = self.ptr = self.clock = 0
        self.net = nn.Sequential(
            nn.Linear(dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 2),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-3)

    def add(self, emb: np.ndarray, pass_rate: float) -> None:
        self.clock += 1
        self.X[self.ptr] = emb
        self.U[self.ptr] = 1.0 if (0.0 < pass_rate < 1.0) else 0.0
        self.P[self.ptr] = float(pass_rate)
        self.T[self.ptr] = self.clock
        self.ptr = (self.ptr + 1) % self.window
        self.size = min(self.size + 1, self.window)
        if self.size >= 32 and self.clock % 8 == 0:
            n = self.size
            age = (self.clock - self.T[:n]).astype(np.float32)
            rec_w = torch.as_tensor(np.exp(-age / 260.0))
            xb = torch.as_tensor(self.X[:n])
            ub = torch.as_tensor(self.U[:n])
            pb = torch.as_tensor(self.P[:n])
            for _ in range(5):
                out = self.net(xb)
                lu = F.binary_cross_entropy_with_logits(out[:, 0], ub, reduction="none")
                lp = F.binary_cross_entropy_with_logits(out[:, 1], pb, reduction="none")
                loss = ((lu + 0.5 * lp) * rec_w).sum() / rec_w.sum().clamp_min(1e-6)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

    @torch.no_grad()
    def pick_from_pool(self, pool_size: int, pool_embs: np.ndarray, rng: np.random.Generator, n_cand: int = 64) -> int:
        if self.size < 32 or rng.uniform() >= self.steer_prob:
            return int(rng.integers(pool_size))
        cand_idx = rng.integers(0, pool_size, size=n_cand)
        out = self.net(torch.as_tensor(pool_embs[cand_idx]))
        u_hat = torch.sigmoid(out[:, 0]).numpy().astype(np.float64)
        p_hat = torch.sigmoid(out[:, 1]).numpy().astype(np.float64)
        # Soft anchored Pre-DAPO: maximize useful-gradient prob x remaining headroom, preserving coverage
        scores = np.clip(u_hat, 1e-3, 1.0) * np.power(np.clip(1.0 - p_hat, 0.02, 1.0), 1.5)
        probs = np.power(scores, 1.8)
        probs /= probs.sum()
        return int(cand_idx[int(rng.choice(n_cand, p=probs))])


def grpo_update_on_batch(
    model: CausalTransformerLM,
    ref_model: CausalTransformerLM,
    opt: torch.optim.Optimizer,
    batch: list[tuple[torch.Tensor, int, np.ndarray, torch.Tensor]],
    kl_coef: float = 0.01,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    epochs: int = 2,
) -> int:
    valid = []
    for seq, plen, rewards, gen_lp in batch:
        r = torch.tensor(rewards, dtype=torch.float32)
        if float(r.std()) < 1e-6:
            continue
        adv = (r - r.mean()) / (r.std() + 1e-6)
        x, y = seq[:, :-1], seq[:, 1:]
        cm = torch.zeros_like(y, dtype=torch.float32)
        cm[:, plen - 1 :] = (y[:, plen - 1 :] != PAD_ID).float()
        with torch.no_grad():
            ref_lp = F.log_softmax(ref_model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1) if kl_coef > 0.0 else None
        valid.append((x, y, cm, adv, gen_lp, ref_lp))
    if not valid:
        return 0

    for _ in range(epochs):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for x, y, cm, adv, old_lp, ref_lp in valid:
            tc = cm.sum().clamp_min(1.0)
            new_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(torch.clamp(new_lp - old_lp, -5.0, 5.0))
            a = adv.unsqueeze(1)
            pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high))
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


def kl_guarded_verified_win_consolidation(
    model: CausalTransformerLM,
    opt: torch.optim.Optimizer,
    win_buf: list[tuple[torch.Tensor, int, float]],
    np_rng: np.random.Generator,
    batch_k: int = 10,
    n_steps: int = 4,
    kl_cap: float = 0.025,
) -> int:
    """Zero-rollout KL-guarded clipped consolidation on rare verified Countdown solutions (RFT-KL).

    Distills rare verified r=1 breakthroughs (0 < pr <= 0.65) under a strict closed-form
    token-level KL(pi_snap || pi) <= kl_cap trust region with clipped log-prob gain (+0.45),
    preventing archive memorization while accelerating RLVR for free.
    """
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
            pg_w = -(torch.clamp(act_lp - s_act_lp, max=0.45) * cm).sum() / tc
            tot_loss = tot_loss + (0.65 * pg_w + 0.30 * kl_s) / len(idxs)
        if tot_kl > kl_cap:
            break
        tot_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done += 1
    return done


def make_eval_sets() -> dict[str, list[dict]]:
    eval_rng = random.Random(55555)
    return {
        "k2": [make_countdown(2, eval_rng) for _ in range(40)],
        "k3": [make_countdown(3, eval_rng) for _ in range(60)],
        "k4": [make_countdown(4, eval_rng) for _ in range(80)],
        "k5": [make_countdown(5, eval_rng) for _ in range(80)],
    }


def evaluate_lm(model: CausalTransformerLM, eval_sets: dict[str, list[dict]]) -> dict[str, float]:
    out = {}
    model.eval()
    with torch.no_grad():
        for name, probs in eval_sets.items():
            ok = 0
            for p in probs:
                seq, plen = model.generate_batch(encode_str(p["prompt"]), n_samples=1, max_new=44, greedy=True)
                gen = decode_ids(seq[0, plen:].tolist())
                ok += int(verify_countdown(p["nums"], p["target"], gen))
            out[name] = ok / max(len(probs), 1)
    model.train()
    out["id_k2_5"] = float(np.mean([out["k2"], out["k3"], out["k4"], out["k5"]]))
    out["hard_k4_5"] = float(np.mean([out["k4"], out["k5"]]))
    return out


def run_one(job):
    arm, seed, total_groups, group_size, batch_prompts, lr, sft_np = job
    torch.set_num_threads(1)
    rng = random.Random(seed * 1009 + 3)
    np_rng = np.random.default_rng(seed * 1009 + 13)
    torch.manual_seed(seed)

    eval_sets = make_eval_sets()
    train_pool = [make_countdown(rng.choice([2, 3, 4, 5]), rng) for _ in range(3200)]

    model = CausalTransformerLM()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sft_np.items()})
    base_ev = evaluate_lm(model, eval_sets)
    ref_model = copy.deepcopy(model)
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    uses_predapo = arm == "focus_rlvr"
    uses_rft = arm in ("rft_grpo", "rft_dapo", "focus_rlvr")
    uses_dapo_batch = arm in ("dapo_grpo", "rft_dapo", "focus_rlvr")

    pool_embs = None
    probe = None
    if uses_predapo:
        chunks = []
        for i in range(0, len(train_pool), 128):
            chunks.append(ref_model.encode_prompts_rich([p["prompt"] for p in train_pool[i : i + 128]]))
        pool_embs = np.concatenate(chunks, axis=0)
        probe = DirectLearnabilityProbe(dim=pool_embs.shape[1], steer_prob=0.55)

    plr_buf: list[dict] = []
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

        from_buf_idx = -1
        if uses_predapo:
            pidx = probe.pick_from_pool(len(train_pool), pool_embs, np_rng, n_cand=64)
        elif arm == "pvl_plr_grpo" and len(plr_buf) >= 24 and np_rng.uniform() < 0.70:
            scores = np.array([x["score"] for x in plr_buf], dtype=np.float64)
            order = np.argsort(-scores)
            ranks = np.empty(len(plr_buf))
            ranks[order] = np.arange(1, len(plr_buf) + 1)
            p_s = ranks ** (-1.0 / 0.3)
            p_s /= p_s.sum()
            from_buf_idx = int(np_rng.choice(len(plr_buf), p=p_s))
            pidx = plr_buf[from_buf_idx]["pidx"]
        else:
            pidx = int(np_rng.integers(len(train_pool)))
        prob = train_pool[pidx]

        seq, plen = model.generate_batch(encode_str(prob["prompt"]), n_samples=group_size, max_new=44, temp=1.0)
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

        if arm == "pvl_plr_grpo":
            sc = pr * (1.0 - pr) + 0.05
            if 0 <= from_buf_idx < len(plr_buf):
                plr_buf[from_buf_idx]["score"] = 0.5 * plr_buf[from_buf_idx]["score"] + 0.5 * sc
            else:
                if len(plr_buf) >= 300:
                    plr_buf.pop(0)
                plr_buf.append({"pidx": pidx, "score": sc})

        gen_lp = None
        if is_useful:
            with torch.no_grad():
                x, y = seq[:, :-1], seq[:, 1:]
                gen_lp = F.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()
            if uses_rft and pr <= 0.65:
                pri = float((1.0 - pr) ** 2.2 + 0.05)
                for wi in [i for i in range(group_size) if rewards[i] > 0.5][:2]:
                    win_buf.append((seq[wi : wi + 1].detach().clone(), plen, pri))
                while len(win_buf) > 256:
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
                    if uses_rft and len(win_buf) >= 12:
                        rft_steps += kl_guarded_verified_win_consolidation(
                            model, opt, win_buf, np_rng, batch_k=10, n_steps=4, kl_cap=0.025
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
                    if uses_rft and len(win_buf) >= 12 and (opt_steps % 2 == 0):
                        rft_steps += kl_guarded_verified_win_consolidation(
                            model, opt, win_buf, np_rng, batch_k=10, n_steps=4, kl_cap=0.025
                        )

        if groups_spent in ckpt_marks:
            ckpts[ckpt_marks[groups_spent]] = evaluate_lm(model, eval_sets)

    ev = evaluate_lm(model, eval_sets)
    elapsed = round(time.monotonic() - t0, 2)
    row = {
        "env": "countdown_rlvr",
        "arm": arm,
        "seed": seed,
        "groups": groups_spent,
        "useful_frac": round(nonzero_groups / max(groups_spent, 1), 3),
        "opt_steps": opt_steps,
        "rft_steps": rft_steps,
        "sft_id": round(base_ev["id_k2_5"], 4),
        "sft_hard": round(base_ev["hard_k4_5"], 4),
        "id_k2_5": round(ev["id_k2_5"], 4),
        "hard_k4_5": round(ev["hard_k4_5"], 4),
        "gain_id": round(ev["id_k2_5"] - base_ev["id_k2_5"], 4),
        "gain_hard": round(ev["hard_k4_5"] - base_ev["hard_k4_5"], 4),
        "k2": round(ev["k2"], 4),
        "k3": round(ev["k3"], 4),
        "k4": round(ev["k4"], 4),
        "k5": round(ev["k5"], 4),
    }
    for tag in ("p25", "p50", "p75"):
        c = ckpts.get(tag, {})
        row[f"{tag}_id"] = round(c.get("id_k2_5", 0.0), 4)
        row[f"{tag}_hard"] = round(c.get("hard_k4_5", 0.0), 4)
    row["elapsed"] = elapsed
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[301, 302, 303, 304, 305, 306])
    ap.add_argument("--groups", type=int, default=1200)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sft-steps", type=int, default=800)
    ap.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent.parent / ".sft_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sft_states = {}
    for s in args.seeds:
        sft_states[s] = train_sft_base(s, n_steps=args.sft_steps, cache_dir=args.cache_dir)

    m0 = CausalTransformerLM()
    m0.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sft_states[args.seeds[0]].items()})
    ev_std = evaluate_lm(m0, make_eval_sets())
    # Also compute pass@8 on k=2..5 to verify true RLVR search headroom!
    rng_p8 = random.Random(42)
    p8_str = []
    m0.eval()
    with torch.no_grad():
        for k in (2, 3, 4, 5):
            ps = [make_countdown(k, rng_p8) for _ in range(25)]
            hits, us = [], []
            for p in ps:
                seq, plen = m0.generate_batch(encode_str(p["prompt"]), n_samples=8, max_new=44, temp=1.0)
                rs = [1.0 if verify_countdown(p["nums"], p["target"], decode_ids(seq[i, plen:].tolist())) else 0.0 for i in range(8)]
                hits.append(float(max(rs) > 0.5))
                us.append(float(0.0 < np.mean(rs) < 1.0))
            p8_str.append(f"k{k}:p1={ev_std[f'k{k}']:.2f}/p8={np.mean(hits):.2f}/u={np.mean(us):.2f}")
    print("Base SFT Countdown:", " | ".join(p8_str), flush=True)
    print(f"Base SFT summary (seed {args.seeds[0]}): id_k2_5={ev_std['id_k2_5']:.3f} hard_k4_5={ev_std['hard_k4_5']:.3f}", flush=True)
    if args.calibrate_only:
        return

    assert args.out is not None
    jobs = [
        (arm, seed, args.groups, args.group_size, args.batch_prompts, args.lr, sft_states[seed])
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
                f"[{idx}/{len(jobs)}] countdown {r['arm']:14s} seed={r['seed']} "
                f"({r['elapsed']}s useful={r['useful_frac']:.2f} steps={r['opt_steps']} "
                f"id={r['id_k2_5']:.3f} hard={r['hard_k4_5']:.3f} "
                f"[k2={r['k2']:.2f} k3={r['k3']:.2f} k4={r['k4']:.2f} k5={r['k5']:.2f}] "
                f"| p50_id={r['p50_id']:.3f} p50_hard={r['p50_hard']:.3f})",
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
