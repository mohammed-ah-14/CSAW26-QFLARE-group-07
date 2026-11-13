"""K-class copy of quantum_model.py. The circuit is the released one (24 angles);
only the linear head grows from 4x2 (+2 bias) to 4xK (+K bias).

With K=2 this is numerically identical to quantum_model.forward / cross_entropy.
"""
import numpy as np
from autograd.scipy.special import logsumexp
from pennylane import numpy as pnp
import pennylane as qml

from quantum_model import N_ANGLES, N_WIRES, circuit  # released circuit, unchanged


def n_params(k):
    return N_ANGLES + N_WIRES * k + k


def forward(features, params, k):
    readout = pnp.stack(circuit(features, params[:N_ANGLES]), axis=-1)
    head = params[N_ANGLES:N_ANGLES + N_WIRES * k].reshape(N_WIRES, k)
    return pnp.dot(readout, head) + params[N_ANGLES + N_WIRES * k:]


def cross_entropy(features, labels, params, k):
    logits = forward(features, params, k)
    observed = logits[np.arange(len(labels)), labels]
    return pnp.mean(logsumexp(logits, axis=1) - observed)


_DERIVATIVES = {}


def loss_gradient(features, labels, params, k):
    if k not in _DERIVATIVES:
        _DERIVATIVES[k] = qml.grad(
            lambda f, y, p: cross_entropy(f, y, p, k), argnums=2
        )
    trainable = pnp.array(params, requires_grad=True)
    return np.asarray(_DERIVATIVES[k](features, labels, trainable))
