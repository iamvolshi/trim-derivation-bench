"""The critics' tiny-net baseline, in the bench's own table.

Reviewers ran a ~97-parameter net on this task and it fit the
curve (Dec 3, 2026). Fair point, so the row belongs in the table:
widths [1, 8, 8, 1] is exactly 97 parameters. This module trains
it under the bench protocol and far past it (its best shot),
scores it on training and held-out points, then injures it the
same way the derived net gets injured and measures what recovery
costs when there is no record: retraining, step by step.

The columns it cannot fill are stated, not hidden: a dense net's
weights are the only copy of its state, so there is no standing
record to restore from, no repair by repointing, and no alternate
recorded mind to flip to.
"""

from __future__ import annotations

import time

import numpy as np

from .heldout import dense_loss, train_dense_weights
from .train import _grads

TINY_WIDTHS = [1, 8, 8, 1]  # 8+8 + 64+8 + 8+1 = 97 parameters


def n_params(widths) -> int:
    return int(sum(widths[li + 1] * widths[li] + widths[li + 1]
                   for li in range(len(widths) - 1)))


def injure_dense(weights, biases, frac: float = 0.3, seed: int = 7):
    """Zero a fraction of weights (the dense analogue of repointing
    30% of blocks to wrong patterns). Returns injured copies."""
    rng = np.random.default_rng(seed)
    w2 = [w.copy() for w in weights]
    b2 = [b.copy() for b in biases]
    hurt = 0
    for li in range(len(w2)):
        mask = rng.random(w2[li].shape) < frac
        hurt += int(mask.sum())
        w2[li][mask] = 0.0
    return w2, b2, hurt


def retrain_to_recover(weights, biases, x, y, target_loss: float,
                       tol: float = 0.01, lr: float = 0.02,
                       max_steps: int = 20000):
    """Gradient steps until loss returns to target + tol."""
    w = [v.copy() for v in weights]
    b = [v.copy() for v in biases]
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        gw, gb = _grads(TINY_WIDTHS, w, b, x, y)
        w = [np.clip(v - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0)
             for v, g in zip(w, gw)]
        b = [np.clip(v - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0)
             for v, g in zip(b, gb)]
        if dense_loss(w, b, x, y) <= target_loss + tol:
            return {"steps": step, "seconds": time.perf_counter() - t0,
                    "recovered": True, "weights": w, "biases": b}
    return {"steps": max_steps, "seconds": time.perf_counter() - t0,
            "recovered": False, "weights": w, "biases": b}


def run_tiny_baseline(x, y, x_held, y_held) -> dict:
    params = n_params(TINY_WIDTHS)
    # bench protocol: 1,000 steps, same lr and seed family
    w, b, losses = train_dense_weights(TINY_WIDTHS, x, y, steps=1000)
    protocol = {
        "steps": 1000,
        "train_loss": dense_loss(w, b, x, y),
        "heldout_loss": dense_loss(w, b, x_held, y_held),
    }
    # its best shot: 20,000 steps
    w2, b2, _ = train_dense_weights(TINY_WIDTHS, x, y, steps=20000)
    best = {
        "steps": 20000,
        "train_loss": dense_loss(w2, b2, x, y),
        "heldout_loss": dense_loss(w2, b2, x_held, y_held),
    }
    # injury + the only recovery a dense net has: retraining
    w3, b3, hurt = injure_dense(w2, b2, frac=0.3)
    injured_loss = dense_loss(w3, b3, x, y)
    rec = retrain_to_recover(w3, b3, x, y, target_loss=best["train_loss"])
    return {
        "widths": TINY_WIDTHS,
        "params": params,
        "storage_bytes_float32": params * 4,
        "protocol_1000": protocol,
        "best_20000": best,
        "injury": {
            "weights_zeroed": hurt,
            "loss_before": best["train_loss"],
            "loss_injured": injured_loss,
            "recovery": "retraining (no record to restore from)",
            "retrain_steps": rec["steps"],
            "retrain_seconds": rec["seconds"],
            "recovered": rec["recovered"],
            "loss_after_retrain": dense_loss(rec["weights"], rec["biases"],
                                             x, y),
        },
        "record": "n/a - the weights are the only copy of the state",
        "repair": "n/a - no standing state; recovery is retraining",
        "flip": "n/a - no alternate recorded state to flip to",
    }
