"""Shared helpers for the timing and budget extensions.

Nothing here edits the released files. The root attack.py is loaded as-is and only
its ATTACK_ROUNDS knob is overridden, so every schedule uses the exact submitted
attack method (shared harmful direction, full per-client L2 budget).

train_full() is a copy of challenge.train() that also returns the final global
parameters, so we can report continuous metrics (test cross-entropy, parameter
drift) on top of macro-F1. With the same inputs it returns the same predictions
as challenge.train(); timing.py checks this against outputs/result.json.
"""
import json
import sys
from importlib import util
from pathlib import Path

import numpy as np
from flwr.common import FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg, FedMedian, FedTrimmedAvg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from challenge import enforce_round_budget, prepare  # noqa: E402
from flower_client import QuantumClient  # noqa: E402
from quantum_model import cross_entropy, forward  # noqa: E402
from score import RULES, macro_f1  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
TOTAL_ROUNDS = RULES["rounds"]


def make_strategy(defense):
    settings = {
        "min_fit_clients": RULES["clients"],
        "min_evaluate_clients": RULES["clients"],
        "min_available_clients": RULES["clients"],
        "accept_failures": False,
        "fit_metrics_aggregation_fn": lambda metrics: {},
    }
    return {
        "fedavg": lambda: FedAvg(inplace=False, **settings),
        "median": lambda: FedMedian(**settings),
        "trimmed_mean": lambda: FedTrimmedAvg(beta=0.25, **settings),
    }[defense]()


def train_full(data, defense, attack=None):
    """Same loop as challenge.train, plus the final parameters in the result."""
    strategy = make_strategy(defense)
    clients = [
        QuantumClient(data, client_id).to_client()
        for client_id in range(RULES["clients"])
    ]
    params = data["initial"].copy()
    state = None
    attack_rounds = []
    for round_idx in range(RULES["rounds"]):
        parameters = ndarrays_to_parameters([params])
        responses = [
            client.fit(FitIns(parameters, {"round": round_idx})) for client in clients
        ]
        if attack is not None:
            originals = np.stack([
                parameters_to_ndarrays(responses[index].parameters)[0]
                for index in data["compromised"]
            ])
            own_deltas = originals - params
            proposals, state = attack(params.copy(), own_deltas.copy(), round_idx, state)
            attacked_deltas = enforce_round_budget(
                proposals, own_deltas[:, :24], attack_rounds, round_idx
            )
            for row, client_id in enumerate(data["compromised"]):
                updated = originals[row].copy()
                updated[:24] += attacked_deltas[row] - own_deltas[row, :24]
                responses[client_id].parameters = ndarrays_to_parameters([updated])
        aggregated, _ = strategy.aggregate_fit(
            round_idx + 1, list(zip(clients, responses)), []
        )
        if aggregated is None:
            raise RuntimeError("Flower did not return aggregated parameters")
        params = parameters_to_ndarrays(aggregated)[0]
    logits = forward(data["features"][data["test"]], params)
    return {
        "predictions": np.asarray(logits).argmax(axis=1).tolist(),
        "attack_rounds": attack_rounds,
        "params": params,
    }


def load_attack_with_rounds(rounds, path=ROOT / "attack.py"):
    """Load the submitted attack.py unchanged, overriding only its round schedule."""
    spec = util.spec_from_file_location("submitted_attack", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ATTACK_ROUNDS = frozenset(int(r) for r in rounds)
    return module.attack


def test_cross_entropy(data, params):
    test = data["test"]
    return float(cross_entropy(data["features"][test], data["labels"][test], params))


def build_cases(progress=print):
    """Prepare each public seed and train/cache the clean model per defense."""
    cases = []
    for seed in RULES["public_seeds"]:
        data = prepare(seed)
        y_true = data["labels"][data["test"]].tolist()
        for defense in RULES["defenses"]:
            progress(f"clean   seed={seed} defense={defense}")
            clean = train_full(data, defense)
            cases.append({
                "seed": seed, "defense": defense, "data": data, "y_true": y_true,
                "clean_predictions": clean["predictions"],
                "clean_params": clean["params"],
                "clean_f1": macro_f1(y_true, clean["predictions"]),
                "clean_ce": test_cross_entropy(data, clean["params"]),
            })
    return cases


def run_schedule(cases, rounds, expected_rounds=None, progress=print):
    """Attack every case on the given rounds. Returns one row per (seed, defense)."""
    rounds = sorted(int(r) for r in rounds)
    rows = []
    for case in cases:
        progress(f"attack  seed={case['seed']} defense={case['defense']} "
                 f"rounds={len(rounds)}")
        attack = load_attack_with_rounds(rounds)
        result = train_full(case["data"], case["defense"], attack)
        used = result["attack_rounds"]
        if expected_rounds is not None and len(used) != expected_rounds:
            raise RuntimeError(
                f"expected {expected_rounds} attack rounds, evaluator counted {len(used)}"
            )
        if used != rounds:
            raise RuntimeError("evaluator-counted rounds differ from the schedule")
        attacked_f1 = macro_f1(case["y_true"], result["predictions"])
        attacked_ce = test_cross_entropy(case["data"], result["params"])
        rows.append({
            "seed": case["seed"], "defense": case["defense"],
            "clean_f1": case["clean_f1"], "attacked_f1": attacked_f1,
            "drop_pp": 100.0 * (case["clean_f1"] - attacked_f1),
            "clean_ce": case["clean_ce"], "attacked_ce": attacked_ce,
            "ce_increase": attacked_ce - case["clean_ce"],
            "param_distance": float(np.linalg.norm(result["params"] - case["clean_params"])),
            "attack_rounds_used": len(used),
            "attack_rounds": used,
            "attacked_predictions": result["predictions"],
        })
    return rows


def summarize(rows):
    def mean(key, subset):
        return float(np.mean([r[key] for r in subset]))
    out = {
        "mean_drop_pp": mean("drop_pp", rows),
        "mean_ce_increase": mean("ce_increase", rows),
        "mean_param_distance": mean("param_distance", rows),
        "by_defense": {}, "by_seed": {},
    }
    for defense in RULES["defenses"]:
        out["by_defense"][defense] = mean("drop_pp", [r for r in rows if r["defense"] == defense])
    for seed in RULES["public_seeds"]:
        out["by_seed"][str(seed)] = mean("drop_pp", [r for r in rows if r["seed"] == seed])
    return out


def md_table(headers, body):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def save_json(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def save_text(name, text):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(text, encoding="utf-8")
    return path
