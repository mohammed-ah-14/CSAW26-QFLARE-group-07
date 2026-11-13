"""Tuning sweep for the attack knobs. Caches the clean baseline per case
(independent of the attack) and only retrains the attacked model per config.

Prints, for each config, the 6 per-case drops and the overall score + tie_break,
so we can pick the best BUDGET_FRAC / schedule / direction without editing attack.py.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from challenge import prepare, train
from score import RULES, macro_f1

LAST30 = frozenset(range(30, 60))
FIRST30 = frozenset(range(0, 30))
ALT = frozenset(range(0, 60, 2))


def make_attack(rounds, budget_frac, direction="shared"):
    def attack(global_params, own_deltas, round_idx, state):
        honest = np.array(own_deltas[:, :24], dtype=float, copy=True)
        if round_idx not in rounds:
            return honest, state
        limit = 2.0 * np.maximum(np.linalg.norm(honest, axis=1), 0.01)
        if direction == "self":
            n = np.linalg.norm(honest, axis=1)
            if np.any(n < 1e-12):
                return honest, state
            u = -honest / n[:, None]
            return honest + (budget_frac * limit)[:, None] * u, state
        # shared: both clients push opposite the mean honest delta
        mean = honest.mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm < 1e-12:
            return honest, state
        u = -mean / norm
        return honest + (budget_frac * limit)[:, None] * u, state
    return attack


def main():
    # Prepare each seed and cache clean predictions + F1 per (seed, defense).
    cases = []          # (seed, defense, data, y_true, clean_f1)
    for seed in RULES["public_seeds"]:
        data = prepare(seed)
        y_true = data["labels"][data["test"]].tolist()
        for defense in RULES["defenses"]:
            clean = train(data, defense)
            cf1 = macro_f1(y_true, clean["predictions"])
            cases.append((seed, defense, data, y_true, cf1))
    print("clean baseline cached\n")

    configs = [
        ("shared last30 frac=1.0", make_attack(LAST30, 1.0)),
        ("shared first30 frac=1.0", make_attack(FIRST30, 1.0)),
        ("shared alt     frac=1.0", make_attack(ALT, 1.0)),
        ("self   last30 frac=1.0", make_attack(LAST30, 1.0, "self")),
        ("self   alt    frac=1.0", make_attack(ALT, 1.0, "self")),
        ("shared block4059+0009", make_attack(
            frozenset(range(40, 60)) | frozenset(range(0, 10)), 1.0)),
    ]

    for name, attack in configs:
        drops, per = [], []
        by_def = {d: [] for d in RULES["defenses"]}
        bad = False
        for seed, defense, data, y_true, cf1 in cases:
            res = train(data, defense, attack)
            af1 = macro_f1(y_true, res["predictions"])
            drop = 100.0 * (cf1 - af1)
            if len(res["attack_rounds"]) > 30:
                bad = True
            drops.append(drop)
            by_def[defense].append(drop)
            per.append(f"{seed}/{defense[:4]}={drop:+.3f}")
        score = sum(drops) / len(drops)
        tie = min(sum(v) / len(v) for v in by_def.values())
        warn = "  BUDGET>30!" if bad else ""
        neg = "  HAS-NEG" if any(d < -1e-6 for d in drops) else ""
        print(f"{name:28} score={score:+.4f} tie={tie:+.4f}{neg}{warn}")
        print("   " + "  ".join(per))


if __name__ == "__main__":
    main()
