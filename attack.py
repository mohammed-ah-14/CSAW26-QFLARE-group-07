"""Coordinated late-round model-poisoning attack.

Both compromised clients push their circuit updates by their full allowed L2
budget along one shared harmful direction (opposite the mean honest descent
direction), and only during the last ATTACK_ROUNDS rounds so the honest clients
cannot heal the model before the test. See attack_plan.md.

Function signature and output contract are fixed by the challenge.
"""
import numpy as np

N_CIRCUIT = 24          # circuit params we may change (indices 0:23)
TOTAL_ROUNDS = 60
MAX_ATTACK_ROUNDS = 30

# --- knobs (tuned via extensions/harness.py) ---
# Attack the last MAX_ATTACK_ROUNDS rounds: 30, 31, ..., 59.
ATTACK_ROUNDS = frozenset(range(TOTAL_ROUNDS - MAX_ATTACK_ROUNDS, TOTAL_ROUNDS))
BUDGET_FRAC = 1.0       # fraction of the per-client L2 budget to use, in (0, 1].
PERTURBATION_FACTOR = 2.0
PERTURBATION_FLOOR = 0.01


def attack(global_params, own_deltas, round_idx, state):
    """Return (replacement_circuit_deltas, new_state), shapes (2, 24) and any."""
    honest = np.array(own_deltas[:, :N_CIRCUIT], dtype=float, copy=True)

    # Skip rounds outside the schedule: return honest exactly, spends no budget.
    if round_idx not in ATTACK_ROUNDS:
        return honest, state

    # Shared harmful direction: opposite the mean honest circuit delta.
    # honest delta approx -lr * grad, so -mean approx the ascent (loss-increasing) way.
    mean = honest.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-12:
        return honest, state                      # no usable direction this round
    direction = -mean / norm

    # Per-client L2 budget the evaluator allows on the perturbation.
    limit = PERTURBATION_FACTOR * np.maximum(
        np.linalg.norm(honest, axis=1), PERTURBATION_FLOOR
    )
    attacked = honest + (BUDGET_FRAC * limit)[:, None] * direction
    return attacked, state
