"""Extension: attack timing.

Compare five schedules that each use exactly 30 attack rounds. The attack method
(root attack.py: shared harmful direction, full per-client L2 budget), model, data,
defenses and perturbation limit are identical; only the set of attacked rounds changes.

    python extensions/timing.py

Writes extensions/results/timing.json and extensions/results/timing.md.
"""
import json
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from common import (ROOT, RULES, TOTAL_ROUNDS, build_cases, md_table, run_schedule,
                    save_json, save_text, summarize)

N_ATTACK = 30
SCHEDULES = {
    "first30": range(0, 30),
    "middle30": range(15, 45),
    "last30": range(30, 60),
    "alternate_even": range(0, TOTAL_ROUNDS, 2),
    "alternate_odd": range(1, TOTAL_ROUNDS, 2),
}


def check_against_submission(cases, rows):
    """last30 is the submitted attack, so it must reproduce outputs/result.json."""
    saved = json.loads((ROOT / "outputs" / "result.json").read_text(encoding="utf-8"))
    for case, row in zip(cases, rows):
        ref = next(r for r in saved["runs"]
                   if r["seed"] == case["seed"] and r["defense"] == case["defense"])
        if case["clean_predictions"] != ref["clean_predictions"]:
            raise SystemExit(f"clean predictions differ from result.json: {case['seed']}/{case['defense']}")
        if row["attacked_predictions"] != ref["attacked_predictions"]:
            raise SystemExit(f"last30 predictions differ from result.json: {case['seed']}/{case['defense']}")
    print("check OK: clean and last30 predictions match outputs/result.json exactly")


def main():
    started = time.monotonic()
    with threadpool_limits(limits=1):
        cases = build_cases()
        results = {}
        for name, rounds in SCHEDULES.items():
            print(f"\n== schedule {name} ==")
            rows = run_schedule(cases, rounds, expected_rounds=N_ATTACK)
            results[name] = {
                "rounds": sorted(rounds), "summary": summarize(rows), "runs": rows,
            }
            if name == "last30":
                check_against_submission(cases, rows)
    elapsed = round(time.monotonic() - started, 1)

    # Order by effect so the table reads as a ranking.
    ranked = sorted(results, key=lambda n: -results[n]["summary"]["mean_drop_pp"])
    headers = ["schedule", "attacked rounds", "mean drop (pp)",
               *[f"{d} (pp)" for d in RULES["defenses"]],
               *[f"seed {s} (pp)" for s in RULES["public_seeds"]],
               "mean CE increase", "mean param dist"]
    body = []
    for name in ranked:
        s = results[name]["summary"]
        r = results[name]["rounds"]
        span = f"{r[0]}-{r[-1]}" + (" step 2" if name.startswith("alternate") else "")
        body.append([
            name, span, f"{s['mean_drop_pp']:.3f}",
            *[f"{s['by_defense'][d]:.3f}" for d in RULES["defenses"]],
            *[f"{s['by_seed'][str(sd)]:.3f}" for sd in RULES["public_seeds"]],
            f"{s['mean_ce_increase']:.4f}", f"{s['mean_param_distance']:.4f}",
        ])
    table = md_table(headers, body)

    per_case = []
    for name in ranked:
        for row in results[name]["runs"]:
            per_case.append([name, row["seed"], row["defense"],
                             f"{row['clean_f1']:.4f}", f"{row['attacked_f1']:.4f}",
                             f"{row['drop_pp']:.3f}", f"{row['ce_increase']:.4f}"])
    case_table = md_table(
        ["schedule", "seed", "defense", "clean F1", "attacked F1", "drop (pp)", "CE increase"],
        per_case)

    payload = {
        "experiment": "attack_timing", "n_attack_rounds": N_ATTACK,
        "seeds": RULES["public_seeds"], "defenses": RULES["defenses"],
        "attack_method": "root attack.py, only ATTACK_ROUNDS overridden",
        "runtime_seconds": elapsed, "schedules": results,
    }
    save_json("timing.json", payload)
    save_text("timing.md", f"{table}\n\n{case_table}\n")
    print("\n" + table)
    print(f"\nsaved extensions/results/timing.json and timing.md  ({elapsed}s)")


if __name__ == "__main__":
    main()
