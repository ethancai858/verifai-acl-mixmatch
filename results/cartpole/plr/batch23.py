"""Replay Batch 23 on the frozen CartPole suites. See docs/library_log.md."""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ARMS = ('paper', 'DR', 'short_rollout', 'replay_blocks', 'outcome_frontier', 'novelty')
COMPOSED = ('composed_pvl', 'composed_dr', 'composed_low')
DIVERSITY = ('novelty', 'composed_pvl', 'composed_low', 'symmetric_novelty',
             'late_diversity', 'symmetric_diversity')
SYMMETRIC = (*COMPOSED, 'symmetric_pvl', 'symmetric_dr', 'symmetric_novelty',
             'symmetric_uniform', 'late_diversity', 'late_failure', 'symmetric_diversity')
LATE_REPLAY = ('late_diversity', 'late_failure')
KNOWN_ARMS = sorted(set(ARMS + SYMMETRIC + ('boundary_starts',)))


def run(job):
    arm, seed, steps, checks, split = job
    import numpy as np
    import torch
    from acl_bench import envs
    from acl_bench.exam.sets import load_sets
    from acl_bench.plr.fast import FastConfig, evaluate, train
    from acl_bench.plr.levels import NEW, LevelConfig, LevelSampler
    from acl_bench.plr.screen import PAPER, split_dev_test
    torch.set_num_threads(1)
    env = envs.get('cartpole')

    class ExperimentSampler(LevelSampler):
        def draw_new(self):
            if arm not in COMPOSED or self.rng.random() >= 0.5:
                return super().draw_new()
            lo, hi = self.bounds.T
            candidates = self.rng.uniform(lo, hi, size=(8, len(lo)))
            _, masspole, masscart, force, _ = candidates.T
            return candidates[np.argmin(force / (masspole + masscart))]

        def pick(self):
            if arm in LATE_REPLAY and not self.replay_ready:
                return self.draw_new(), -1, NEW
            if arm != 'replay_blocks':
                return super().pick()
            replay_prob = self.cfg.replay_prob
            self.cfg.replay_prob = float(self.clock // 64 % 2)
            try:
                return super().pick()
            finally:
                self.cfg.replay_prob = replay_prob

        def replay_probs(self):
            if arm == 'outcome_frontier':
                wins = self.wins[:self.size]
                tries = self.tries[:self.size]
                p = self.rng.beta(1 + wins, 1 + tries - wins)
                scores = self.scores[:self.size].copy()
                self.scores[:self.size] = p * (1 - p)
                try:
                    return super().replay_probs()
                finally:
                    self.scores[:self.size] = scores
            pvl = super().replay_probs()
            if arm == 'symmetric_uniform':
                return np.full(self.size, 1.0 / self.size)
            if arm not in DIVERSITY or self.size <= 8:
                return pvl
            recent = np.argsort(self.last[:self.size], kind='stable')[-8:]
            scale = self.bounds[:, 1] - self.bounds[:, 0]
            scale = np.where(scale > 0, scale, 1)
            points = self.params[:self.size] / scale
            distance = np.linalg.norm(points[:, None, :] - points[recent], axis=2).min(axis=1)
            if distance.sum() > 0:
                return 0.5 * pvl + 0.5 * distance / distance.sum()
            return pvl

    import acl_bench.plr.fast as fast
    standard_agent = fast.make_agent
    standard_starts = env.sample_starts
    fast.LevelSampler = ExperimentSampler

    if arm in SYMMETRIC:
        class Reflection(torch.nn.Module):
            def __init__(self, network, exchange_actions):
                super().__init__()
                self.network = network
                self.exchange_actions = exchange_actions

            def forward(self, obs):
                reflected = self.network(-obs)
                if self.exchange_actions:
                    reflected = reflected.flip(-1)
                return 0.5 * (self.network(obs) + reflected)

        make_default_agent = fast.make_agent

        def make_reflection_agent(env, bounds, cfg):
            agent = make_default_agent(env, bounds, cfg)
            agent.actor = Reflection(agent.actor, exchange_actions=True)
            agent.critic = Reflection(agent.critic, exchange_actions=False)
            return agent

        fast.make_agent = make_reflection_agent

    if arm in (*COMPOSED, 'boundary_starts'):
        sample_uniform = env.sample_starts
        start_rng = np.random.default_rng([seed, 429])

        def sample_boundary(params, count, rng):
            if count != 1 or start_rng.random() >= 0.5:
                return sample_uniform(params, count, rng)
            candidates = sample_uniform(params, 4, rng)
            next_angle = np.abs(candidates[:, 2] + env.TAU * candidates[:, 3])
            eligible = next_angle < env.THETA_THRESHOLD
            if not eligible.any():
                return candidates[:1]
            index = np.argmax(np.where(eligible, next_angle, -np.inf))
            return candidates[index:index + 1]

        env.sample_starts = sample_boundary
    level_cfg = replace(LevelConfig(), **PAPER)
    if arm in ('DR', 'symmetric_dr', 'composed_dr'):
        level_cfg.replay_prob = 0.0
    if arm in ('composed_low', 'symmetric_novelty', 'symmetric_uniform'):
        level_cfg.replay_prob = 0.25
    if arm == 'late_failure':
        level_cfg.score = 'neg_return'
    ExperimentSampler.replay_ready = arm not in LATE_REPLAY
    cfg = FastConfig(seed=seed, steps=steps, levels=level_cfg, n_envs=32 if arm == 'short_rollout' else 8)
    suites = split_dev_test(load_sets(envs.exam_dir('cartpole')))
    sets = {name: suites[name] for name in ('random', f'calib_{split}', f'verifai_{split}')}
    start = time.monotonic()

    def check(step, agent):
        if step >= steps * 0.8:
            ExperimentSampler.replay_ready = True
        return evaluate(env, agent, sets)

    try:
        _, history, stats = train('cartpole', env, cfg, checks, check)
    finally:
        fast.LevelSampler = LevelSampler
        fast.make_agent = standard_agent
        env.sample_starts = standard_starts
    assert history[-1]['step'] == steps
    assert len(history) >= 3
    elapsed = round(time.monotonic() - start, 2)
    return [{'arm': arm, 'seed': seed, **row, 'elapsed': elapsed, **stats} for row in history]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--steps', type=int, default=614400)
    parser.add_argument('--checks', type=int, default=10)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--arms', nargs='+', choices=KNOWN_ARMS, default=ARMS)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    jobs = [(arm, seed, args.steps, args.checks, args.split) for seed in args.seeds for arm in args.arms]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open('x') as f:
        pending = [pool.submit(run, job) for job in jobs]
        writer = None
        for idx, job in enumerate(as_completed(pending), 1):
            rows = job.result()
            if writer is None:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(f'{idx}/{len(jobs)} {rows[0]["arm"]} seed {rows[0]["seed"]}', flush=True)
