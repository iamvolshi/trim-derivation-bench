"""Learning by repointing.

Each step: backprop gives the direction each weight wants to move. The
trainer computes the target value, snaps it to the granularity grid, and
points the connection at the table entry for that value, minting the entry
if the table does not hold it yet. The network never stores a float; the
table grows only where the grid has no entry yet.

The dense baseline trains the same architecture with plain floats, same
steps, same learning rate, so the loss comparison is honest.
"""

from __future__ import annotations

import numpy as np

from .net import GRID, PointerNet
from .table import WeightTable


def _grads(widths, weights, biases, x, y):
    """Backprop on materialized matrices. Returns grads per layer."""
    acts = [x]
    h = x
    for li in range(len(weights)):
        h = h @ weights[li].T + biases[li]
        if li < len(weights) - 1:
            h = np.tanh(h)
        acts.append(h)
    n = x.shape[0]
    delta = 2.0 * (acts[-1] - y) / n
    gw, gb = [], []
    for li in reversed(range(len(weights))):
        gw.append(delta.T @ acts[li])
        gb.append(delta.sum(axis=0))
        if li > 0:
            delta = (delta @ weights[li]) * (1.0 - acts[li] ** 2)
    return gw[::-1], gb[::-1]


def train_pointer(net: PointerNet, x, y, steps: int = 1000, lr: float = 0.02,
                  authority: float = 6.0, consolidate_every: int = 50) -> list[float]:
    """Train by repointing, with KATIE-style consolidation.

    Pointer moves during training are optimizer churn, not belief changes.
    The ledger records a move only at consolidation: one row per connection
    whose standing entry changed since the last consolidation. Entry births
    (mints) are always recorded; they are the table growing.
    """
    losses = []
    standing_w = [p.copy() for p in net.pointers]
    standing_b = [b.copy() for b in net.bias_kids]
    # Error feedback: the leftover fraction of each update is carried
    # forward (optimizer state, discarded at inference). Without it,
    # per-weight updates shrink below half a grid step as nets widen
    # and pointers freeze. The stored model stays pointers + table.
    resid_w = [np.zeros_like(p, dtype=np.float64) for p in net.pointers]
    resid_b = [np.zeros_like(b, dtype=np.float64) for b in net.bias_kids]
    for step in range(steps):
        weights = [net.weights(li) for li in range(len(net.pointers))]
        biases = [net.biases(li) for li in range(len(net.pointers))]
        gw, gb = _grads(net.widths, weights, biases, x, y)
        for li in range(len(net.pointers)):
            raw = weights[li] + resid_w[li] - lr * np.clip(gw[li], -1.0, 1.0)
            target = np.clip(raw, -8.0, 8.0)
            snapped = np.round(np.round(target / GRID) * GRID, 10)
            resid_w[li] = target - snapped
            fan_out, fan_in = target.shape
            for i in range(fan_out):
                for j in range(fan_in):
                    kid = net.table.mint(float(snapped[i, j]),
                                         authority=authority, origin="mint")
                    net.pointers[li][i, j] = kid
            braw = biases[li] + resid_b[li] - lr * np.clip(gb[li], -1.0, 1.0)
            btarget = np.clip(braw, -8.0, 8.0)
            bsnapped = np.round(np.round(btarget / GRID) * GRID, 10)
            resid_b[li] = btarget - bsnapped
            for i in range(len(btarget)):
                kid = net.table.mint(float(bsnapped[i]),
                                     authority=authority, origin="mint")
                net.bias_kids[li][i] = kid
        if (step + 1) % consolidate_every == 0 or step == steps - 1:
            _consolidate(net, standing_w, standing_b, authority)
            standing_w = [p.copy() for p in net.pointers]
            standing_b = [b.copy() for b in net.bias_kids]
        losses.append(net.loss(x, y))
    return losses


def _consolidate(net: PointerNet, standing_w, standing_b, authority: float) -> None:
    net.recount_uses()
    for li in range(len(net.pointers)):
        changed = np.argwhere(net.pointers[li] != standing_w[li])
        for i, j in changed:
            net.table.point(net._name(li, int(i), int(j)),
                            int(net.pointers[li][i, j]), authority,
                            "consolidate", from_kid=int(standing_w[li][i, j]))
        bchanged = np.argwhere(net.bias_kids[li] != standing_b[li])
        for i in bchanged[:, 0]:
            net.table.point(net._bname(li, int(i)),
                            int(net.bias_kids[li][i]), authority,
                            "consolidate", from_kid=int(standing_b[li][i]))


def train_dense(widths, x, y, steps: int = 1000, lr: float = 0.02, seed: int = 11):
    rng = np.random.default_rng(seed)
    weights, biases = [], []
    for li in range(len(widths) - 1):
        scale = np.sqrt(2.0 / widths[li])
        weights.append(rng.normal(0.0, scale, size=(widths[li + 1], widths[li])))
        biases.append(np.zeros(widths[li + 1]))
    losses = []
    for _ in range(steps):
        gw, gb = _grads(widths, weights, biases, x, y)
        weights = [np.clip(w - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0) for w, g in zip(weights, gw)]
        biases = [np.clip(b - lr * np.clip(g, -1.0, 1.0), -8.0, 8.0) for b, g in zip(biases, gb)]
        h = x
        for li in range(len(weights)):
            h = h @ weights[li].T + biases[li]
            if li < len(weights) - 1:
                h = np.tanh(h)
        losses.append(float(np.mean((h - y) ** 2)))
    return losses


def injure(net: PointerNet, frac: float = 0.3, seed: int = 7) -> list[tuple[int, int, int, int]]:
    """Repoint a fraction of connections to wrong entries. Returns the
    (layer, i, j, original_kid) list so restore can walk it back."""
    rng = np.random.default_rng(seed)
    hurt = []
    n_entries = len(net.table.entries)
    for li in range(len(net.pointers)):
        fan_out, fan_in = net.pointers[li].shape
        for i in range(fan_out):
            for j in range(fan_in):
                if rng.random() < frac:
                    old = int(net.pointers[li][i, j])
                    wrong = int(rng.integers(1, n_entries + 1))
                    if wrong != old:
                        net.repoint(li, i, j, wrong, 5.0, "injury")
                        hurt.append((li, i, j, old))
    return hurt


def restore(net: PointerNet, hurt: list[tuple[int, int, int, int]],
            dock: float = 0.6) -> None:
    """Point every injured connection back at its pre-injury entry.

    The scar: restored authority is docked below the original, and the
    injury rows stay in the ledger. Nothing is erased.
    """
    for li, i, j, old_kid in hurt:
        net.repoint(li, i, j, old_kid, authority=6.0 * dock, reason="restore")
