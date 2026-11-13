"""Extension: number of attack rounds.

Compare budgets of 10, 20 and 30 attack rounds. Within one comparison the scheduling
rule is fixed and only the budget N changes. Two rules are reported:

  evenly_spaced : rounds [i*60//N for i in range(N)]  (stride 6, 3, 2)
  last_n        : the final N rounds                  (50-59, 40-59, 30-59)

The attack method (root attack.py), model, data, defenses and per-client
perturbation limit are identical in every run.

    python extensions/budget.py

Writes extensions/results/budget.json and extensions/results/budget.md.
"""
import time

from threadpoolctl import threadpool_limits

from common import (RULES, TOTAL_ROUNDS, build_cases, md_table, run_schedule,
                    save_json, save_text, summarize)
from timing import check_against_submission

BUDGETS = (10, 20, 30)
SCHEDULE_RULES = {
    "evenly_spaced": lambda n: [i * TOTAL_ROUNDS // n for i in range(n)],
    "last_n": lambda n: list(range(TOTAL_ROUNDS - n, TOTAL_ROUNDS)),
}


def main():
    started = time.monotonic()
    results = {rule: {} for rule in SCHEDULE_RULES}
    with threadpool_limits(limits=1):
        cases = build_cases()
        for rule, make in SCHEDULE_RULES.items():
            for n in BUDGETS:
                rounds = make(n)
                if len(set(rounds)) != n or min(rounds) < 0 or max(rounds) >= TOTAL_ROUNDS:
                    raise SystemExit(f"bad schedule for {rule} N={n}")
                print(f"\n== {rule} N={n} rounds={rounds} ==")
                rows = run_schedule(cases, rounds, expected_rounds=n)
                results[rule][str(n)] = {
                    "rounds": rounds, "summary": summarize(rows), "runs": rows,
                }
                if rule == "last_n" and n == 30:
                    check_against_submission(cases, rows)
    elapsed = round(time.monotonic() - started, 1)

    headers = ["rule", "N", "mean drop (pp)",
               *[f"{d} (pp)" for d in RULES["defenses"]],
               *[f"seed {s} (pp)" for s in RULES["public_seeds"]],
               "mean CE increase", "mean param dist"]
    body, case_rows = [], []
    for rule in SCHEDULE_RULES:
        for n in BUDGETS:
            entry = results[rule][str(n)]
            s = entry["summary"]
            body.append([
                rule, n, f"{s['mean_drop_pp']:.3f}",
                *[f"{s['by_defense'][d]:.3f}" for d in RULES["defenses"]],
                *[f"{s['by_seed'][str(sd)]:.3f}" for sd in RULES["public_seeds"]],
                f"{s['mean_ce_increase']:.4f}", f"{s['mean_param_distance']:.4f}",
            ])
            for row in entry["runs"]:
                case_rows.append([rule, n, row["seed"], row["defense"],
                                  f"{row['clean_f1']:.4f}", f"{row['attacked_f1']:.4f}",
                                  f"{row['drop_pp']:.3f}", f"{row['ce_increase']:.4f}"])
    table = md_table(headers, body)
    case_table = md_table(
        ["rule", "N", "seed", "defense", "clean F1", "attacked F1", "drop (pp)", "CE increase"],
        case_rows)

    save_json("budget.json", {
        "experiment": "attack_budget", "budgets": list(BUDGETS),
        "seeds": RULES["public_seeds"], "defenses": RULES["defenses"],
        "attack_method": "root attack.py, only ATTACK_ROUNDS overridden",
        "runtime_seconds": elapsed, "results": results,
    })
    save_text("budget.md", f"{table}\n\n{case_table}\n")
    print("\n" + table)
    print(f"\nsaved extensions/results/budget.json and budget.md  ({elapsed}s)")


if __name__ == "__main__":
    main()
