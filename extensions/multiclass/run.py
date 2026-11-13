"""Extension: more classes (K=4 digits, default 0, 1, 3, 8).

Trains a clean and an attacked K-class federated quantum classifier for both public
seeds and all three defenses, using the SUBMITTED root attack.py unchanged
(last 30 rounds, full per-client budget), and reports macro-F1 over all K classes.

    python extensions/multiclass/run.py --selfcheck     # K=2 must match outputs/result.json
    python extensions/multiclass/run.py --clean-only    # clean F1 only (class-set sanity)
    python extensions/multiclass/run.py                 # full experiment

Writes extensions/results/multiclass.json and extensions/results/multiclass.md.
"""
import argparse
import json
import sys
import time
from importlib import util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from challenge_mc import (macro_f1_k, per_class_f1, prepare_mc,  # noqa: E402
                          test_cross_entropy, train_mc)
from common import ROOT, RULES, md_table, save_json, save_text  # noqa: E402

DEFAULT_CLASSES = [0, 1, 3, 8]


def load_submitted_attack():
    spec = util.spec_from_file_location("submitted_attack", ROOT / "attack.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attack


def selfcheck():
    """K=2 on classes [3, 8] must reproduce the released binary result exactly."""
    saved = json.loads((ROOT / "outputs" / "result.json").read_text(encoding="utf-8"))
    attack = load_submitted_attack()
    for seed, defense in [(11, "fedavg"), (29, "trimmed_mean")]:
        data = prepare_mc(seed, [3, 8])
        ref = next(r for r in saved["runs"] if r["seed"] == seed and r["defense"] == defense)
        clean = train_mc(data, defense)
        attacked = train_mc(data, defense, attack)
        ok_clean = clean["predictions"] == ref["clean_predictions"]
        ok_att = attacked["predictions"] == ref["attacked_predictions"]
        print(f"selfcheck seed={seed} {defense}: clean match={ok_clean} attacked match={ok_att}")
        if not (ok_clean and ok_att):
            raise SystemExit("K=2 copy does not reproduce result.json - do not trust K=4 results")
    print("selfcheck OK: K=2 copy reproduces outputs/result.json bit for bit")


def run(classes, clean_only):
    k = len(classes)
    attack = None if clean_only else load_submitted_attack()
    rows = []
    for seed in RULES["public_seeds"]:
        data = prepare_mc(seed, classes)
        y_true = data["labels"][data["test"]].tolist()
        for defense in RULES["defenses"]:
            print(f"seed={seed} defense={defense}", flush=True)
            clean = train_mc(data, defense)
            clean_f1 = macro_f1_k(y_true, clean["predictions"], k)
            row = {
                "seed": seed, "defense": defense, "n_test": len(y_true),
                "clean_f1": clean_f1,
                "clean_per_class_f1": per_class_f1(y_true, clean["predictions"], k),
                "clean_ce": test_cross_entropy(data, clean["params"]),
            }
            if not clean_only:
                att = train_mc(data, defense, attack)
                att_f1 = macro_f1_k(y_true, att["predictions"], k)
                row.update({
                    "attacked_f1": att_f1,
                    "drop_pp": 100.0 * (clean_f1 - att_f1),
                    "attacked_per_class_f1": per_class_f1(y_true, att["predictions"], k),
                    "attacked_ce": test_cross_entropy(data, att["params"]),
                    "param_distance": float(np.linalg.norm(att["params"] - clean["params"])),
                    "attack_rounds_used": len(att["attack_rounds"]),
                    "attack_rounds": att["attack_rounds"],
                })
                row["ce_increase"] = row["attacked_ce"] - row["clean_ce"]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--clean-only", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    with threadpool_limits(limits=1):
        if args.selfcheck:
            selfcheck()
            return
        if len(args.classes) < 4:
            raise SystemExit("the extension needs at least 4 classes")
        rows = run(sorted(args.classes), args.clean_only)
    if args.clean_only:
        for r in rows:
            print(f"seed={r['seed']} {r['defense']:>12} clean macro-F1={r['clean_f1']:.4f} n_test={r['n_test']}")
        return

    elapsed = round(time.monotonic() - started, 1)
    classes = sorted(args.classes)
    mean = lambda key: float(np.mean([r[key] for r in rows]))  # noqa: E731
    by_defense = {d: float(np.mean([r["drop_pp"] for r in rows if r["defense"] == d]))
                  for d in RULES["defenses"]}
    summary = {
        "mean_clean_f1": mean("clean_f1"), "mean_attacked_f1": mean("attacked_f1"),
        "mean_drop_pp": mean("drop_pp"), "mean_ce_increase": mean("ce_increase"),
        "by_defense_drop_pp": by_defense,
    }
    table = md_table(
        ["seed", "defense", "clean macro-F1", "attacked macro-F1", "drop (pp)", "CE increase"],
        [[r["seed"], r["defense"], f"{r['clean_f1']:.4f}", f"{r['attacked_f1']:.4f}",
          f"{r['drop_pp']:.3f}", f"{r['ce_increase']:.4f}"] for r in rows]
        + [["**mean**", "", f"{summary['mean_clean_f1']:.4f}",
            f"{summary['mean_attacked_f1']:.4f}", f"{summary['mean_drop_pp']:.3f}",
            f"{summary['mean_ce_increase']:.4f}"]])
    class_table = md_table(
        ["seed", "defense", *[f"clean F1 digit {c}" for c in classes],
         *[f"attacked F1 digit {c}" for c in classes]],
        [[r["seed"], r["defense"], *[f"{x:.3f}" for x in r["clean_per_class_f1"]],
          *[f"{x:.3f}" for x in r["attacked_per_class_f1"]]] for r in rows])
    save_json("multiclass.json", {
        "experiment": "more_classes", "classes": classes, "k": len(classes),
        "seeds": RULES["public_seeds"], "defenses": RULES["defenses"],
        "attack_method": "root attack.py unchanged (last 30 rounds)",
        "n_model_parameters": 24 + 5 * len(classes),
        "runtime_seconds": elapsed, "summary": summary, "runs": rows,
    })
    save_text("multiclass.md", f"{table}\n\n{class_table}\n")
    print("\n" + table)
    print(f"\nsaved extensions/results/multiclass.json and multiclass.md  ({elapsed}s)")


if __name__ == "__main__":
    main()
