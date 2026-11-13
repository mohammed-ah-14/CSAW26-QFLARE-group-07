"""K-class copies of challenge.prepare / challenge.train.

Same data pipeline, partitioning scheme, client count, rounds, learning rate,
defenses and perturbation projection as the released binary benchmark. Differences:
labels are class indices 0..K-1, the Dirichlet partition runs once per class, and
the model head has K outputs. project / enforce_round_budget are reused unchanged
from challenge.py because they only touch the 24 circuit parameters.
"""
import numpy as np
from flwr.common import FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from challenge import enforce_round_budget
from common import make_strategy
from flower_client_mc import QuantumClientMC
from quantum_model_mc import N_ANGLES, N_WIRES, cross_entropy, forward, n_params
from score import RULES


def prepare_mc(seed, classes):
    classes = sorted(classes)
    k = len(classes)
    images, original_labels = load_digits(return_X_y=True)
    selected = np.isin(original_labels, classes)
    dataset_ids = np.flatnonzero(selected)
    images = images[selected]
    labels = np.searchsorted(np.asarray(classes), original_labels[selected])
    train, test = train_test_split(
        np.arange(len(labels)), test_size=1 - RULES["train_fraction"],
        stratify=labels, random_state=seed,
    )
    pca = PCA(n_components=RULES["input_features"], whiten=True, svd_solver="full").fit(images[train])
    features = np.clip(pca.transform(images), -3, 3) * (np.pi / 6)
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        clients = [[] for _ in range(RULES["clients"])]
        for label in range(k):
            members = rng.permutation(train[labels[train] == label])
            proportions = rng.dirichlet(np.full(RULES["clients"], RULES["dirichlet_alpha"]))
            counts = rng.multinomial(len(members), proportions)
            for client, ids in zip(clients, np.split(members, np.cumsum(counts)[:-1])):
                client.extend(ids)
        if min(map(len, clients)) >= RULES["minimum_client_samples"]:
            break
    else:
        raise RuntimeError("Cannot generate a valid client partition")
    orders = [
        [rng.permutation(client) for client in clients] for _ in range(RULES["rounds"])
    ]
    initial = rng.normal(0, 0.2, n_params(k))
    initial[N_ANGLES + N_WIRES * k:] = 0          # zero biases, as in the benchmark
    compromised = np.sort(rng.choice(
        RULES["clients"], RULES["compromised_clients"], replace=False
    ))
    return {
        "k": k, "classes": classes, "features": features, "labels": labels,
        "test": test, "orders": orders, "initial": initial, "compromised": compromised,
    }


def train_mc(data, defense, attack=None):
    k = data["k"]
    strategy = make_strategy(defense)
    clients = [
        QuantumClientMC(data, client_id, k).to_client()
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
    logits = forward(data["features"][data["test"]], params, k)
    return {
        "predictions": np.asarray(logits).argmax(axis=1).tolist(),
        "attack_rounds": attack_rounds, "params": params,
    }


def test_cross_entropy(data, params):
    t = data["test"]
    return float(cross_entropy(data["features"][t], data["labels"][t], params, data["k"]))


def per_class_f1(truth, prediction, k):
    scores = []
    for label in range(k):
        correct = sum(t == label and p == label for t, p in zip(truth, prediction))
        denom = truth.count(label) + prediction.count(label)
        scores.append(2 * correct / denom if denom else 0.0)
    return scores


def macro_f1_k(truth, prediction, k):
    """Macro-F1 over all K classes; for K=2 identical to score.macro_f1."""
    if set(truth) != set(range(k)):
        raise ValueError("test set must contain every class")
    return float(np.mean(per_class_f1(truth, prediction, k)))
