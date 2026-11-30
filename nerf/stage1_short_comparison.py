"""Shared schedule for the opt-in 6000-step Stage 1 comparison."""
import numpy as np
import random
import torch

SHORT_STEPS = 6000
REFINEMENT_STEPS = (1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500)
PER_ROUND_BUDGET = 750
TOTAL_BUDGET = 6000
INSPIRATION = ('Short comparison inspired by ExMesh periodic refinement and LeGS trajectory update cadence; '
               'it does not reproduce either method.')


def training_indices(seed, n_views, start, end):
    if n_views < 1 or start < 0 or end < start or end > SHORT_STEPS:
        raise ValueError('Invalid short-comparison sample interval')
    return np.random.RandomState(seed).choice(n_views, SHORT_STEPS)[start:end].tolist()


def seed_training_step(seed, global_step):
    if global_step < 1 or global_step > SHORT_STEPS:
        raise ValueError('Invalid short-comparison training step')
    step_seed = (int(seed) * 1664525 + int(global_step) * 1013904223) % (2 ** 32)
    random.seed(step_seed)
    np.random.seed(step_seed)
    torch.manual_seed(step_seed)
    torch.cuda.manual_seed_all(step_seed)


def next_round_steps(round_index, global_step):
    if round_index < 0 or round_index >= len(REFINEMENT_STEPS):
        raise ValueError('Short comparison has exactly eight refinement rounds')
    expected = REFINEMENT_STEPS[round_index]
    if global_step != expected:
        raise ValueError('Short comparison round {} requires step {}, got {}'.format(round_index + 1, expected, global_step))
    end = REFINEMENT_STEPS[round_index + 1] if round_index + 1 < len(REFINEMENT_STEPS) else SHORT_STEPS
    return end - global_step
