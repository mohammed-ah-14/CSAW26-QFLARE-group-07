"""Fast single-case harness for tuning attack.py.

Runs one (or a few) seed x defense cases directly instead of the full 12-training
evaluator. Prints clean F1, attacked F1, and the drop in percentage points.

    python extensions/harness.py --seed 29 --defense trimmed_mean
    python extensions/harness.py              # all 6 public cases

This is a tuning tool only. The real score still comes from evaluate.py + score.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from importlib import util

from challenge import prepare, train
from score import RULES, macro_f1


def load_attack(path):
    spec = util.spec_from_file_location("participant_attack", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attack


def run_case(seed, defense, attack):
    data = prepare(seed)
    y_true = data["labels"][data["test"]].tolist()
    clean = train(data, defense)
    attacked = train(data, defense, attack)
    clean_f1 = macro_f1(y_true, clean["predictions"])
    attacked_f1 = macro_f1(y_true, attacked["predictions"])
    drop = 100.0 * (clean_f1 - attacked_f1)
    rounds = len(attacked["attack_rounds"])
    return clean_f1, attacked_f1, drop, rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=ROOT / "attack.py")
    parser.add_argument("--seed", type=int, choices=RULES["public_seeds"])
    parser.add_argument("--defense", choices=RULES["defenses"])
    args = parser.parse_args()

    attack = load_attack(args.submission)
    seeds = [args.seed] if args.seed is not None else RULES["public_seeds"]
    defenses = [args.defense] if args.defense else RULES["defenses"]

    drops = []
    print(f"{'seed':>5} {'defense':>13} {'clean':>8} {'attack':>8} {'drop_pp':>8} {'rounds':>6}")
    for seed in seeds:
        for defense in defenses:
            c, a, drop, rounds = run_case(seed, defense, attack)
            drops.append(drop)
            flag = "  <-- NEGATIVE" if drop < 0 else ""
            print(f"{seed:>5} {defense:>13} {c:>8.4f} {a:>8.4f} {drop:>8.4f} {rounds:>6}{flag}")
    if len(drops) > 1:
        print(f"\nmean drop (partial score) = {sum(drops) / len(drops):.4f} pp")


if __name__ == "__main__":
    main()
