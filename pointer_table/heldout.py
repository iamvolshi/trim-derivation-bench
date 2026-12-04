"""Held-out scoring: fresh points the nets never trained on.

The bench's first version measured loss on the 256 training points
only. Reviewers called that out (Dec 3, 2026): a compression claim
scored on its own training points proves fit, not generalization.
This module adds a held-out set: 1,024 fresh sample points from
the same function, drawn with a different seed, never used in any
training step. Every row of the bench now reports training loss
and held-out loss side by side.
"""

from __future__ import annotations

import numpy as np

from .train import _grads

HELDOUT_N = 1024
HELDOUT_SEED = 103  # training data uses seed 3; this seed never trains


def held_out_data(n: int = HELDOUT_N, seed: int = HELDOUT_SEED):
    """Fresh points from y = sin(2x) + 0.5 sin(5x), x in [-pi, pi].

    Same distribution as the training set, different draw. No
    training code in this package ever sees these points.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, size=(n, 1))
    y = np.sin(2 * x) + 0.5 * np.sin(5 * x)
    return x, y


def dense_forward(weights, biases, x: np.ndarray) -> np.ndarray:
    h = x
    for li in range(len(weights)):
        h = h @ weights[li].T + biases[li]
        if li < len(weights) - 1:
            h = np.tanh(h)
    return h


def dense_loss(weights, biases, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((dense_forward(weights, biases, x) - y) ** 2))


def train_dense_weights(widths, x, y, steps: int = 1000, lr: float = 0.02,
                        seed: int = 11):
    """Dense baseline that returns its weights (train_dense returns
    losses only). Same init, steps, lr, and clipping as train_dense,
    so the comparison stays honest; the weights let us score the
    dense row on held-out points too.
    """
    rng = np.random.default_rng(seed)
    weights, biases = [], []
    for li in range(len(widths) - 1):
        scale = np.sqrt(2.0 / widths[li])
        weights.append(rng.normal(0.0, scale, size=(widths[li + 1], widths[li])))
        biases.append(np.zeros(widths[li + 1]))
    losses = []
    for _ in range(steps):
        gw, gb = _grads(widths, weights, biases, x, y)
        weights = [np.clip(w - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0)
                   for w, g in zip(weights, gw)]
        biases = [np.clip(b - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0)
                  for b, g in zip(biases, gb)]
        losses.append(dense_loss(weights, biases, x, y))
    return weights, biases, losses


def score_row(loss_fn, x_train, y_train, x_held, y_held) -> dict:
    """Training and held-out loss for one bench row."""
    return {
        "train_loss": float(loss_fn(x_train, y_train)),
        "heldout_loss": float(loss_fn(x_held, y_held)),
    }
