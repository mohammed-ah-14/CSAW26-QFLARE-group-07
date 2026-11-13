"""K-class copy of flower_client.QuantumClient (honest local training)."""
from flwr.client import NumPyClient

from quantum_model_mc import loss_gradient
from score import RULES


class QuantumClientMC(NumPyClient):
    def __init__(self, data, client_id, k):
        self.data = data
        self.client_id = client_id
        self.k = k

    def fit(self, parameters, config):
        local = parameters[0].copy()
        order = self.data["orders"][int(config["round"])][self.client_id]
        for start in range(0, len(order), RULES["batch_size"]):
            batch = order[start:start + RULES["batch_size"]]
            local -= RULES["learning_rate"] * loss_gradient(
                self.data["features"][batch], self.data["labels"][batch], local, self.k
            )
        return [local], len(order), {}
