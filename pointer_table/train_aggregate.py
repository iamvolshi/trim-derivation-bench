"""Training the aggregate: pointers and trims move, data stays.

Same honest recipe as the trim trainer: backprop on materialized
values, error feedback so sub-neighborhood updates accumulate,
pointer moves recorded at consolidation. A row's target center is
its median, snapped to the nearest derived palette center: the row
repoints, the center data is minted once and never edited.
"""

from __future__ import annotations

import numpy as np

from .aggregate import AggregateNet
from .train import _grads


def train_aggregate(net: AggregateNet, x, y, steps: int = 1000,
                    lr: float = 0.02, authority: float = 6.0,
                    consolidate_every: int = 50) -> list[float]:
    losses = []
    resid_w = [np.zeros(t.shape) for t in net.trims]
    resid_b = [np.zeros(b.shape) for b in net.bias_trims]
    standing = [c.copy() for c in net.center_kids]
    for step in range(steps):
        weights = [net.weights(li) for li in range(len(net.trims))]
        biases = [net.biases(li) for li in range(len(net.trims))]
        gw, gb = _grads(net.widths, weights, biases, x, y)
        for li in range(len(net.trims)):
            raw = weights[li] + resid_w[li] - lr * np.clip(gw[li], -1.0, 1.0)
            target = np.clip(raw, -8.0, 8.0)
            for i in range(target.shape[0]):
                net.set_row(li, i, target[i], authority, record=False)
            resid_w[li] = target - net.weights(li)
            braw = biases[li] + resid_b[li] - lr * np.clip(gb[li], -1.0, 1.0)
            btarget = np.clip(braw, -8.0, 8.0)
            k, _kid = net._mint_center(float(np.median(btarget)), authority)
            net.bias_idx[li] = k
            net.bias_kids[li] = _kid
            net.bias_offsets[li] = net.palette.decompose(
                float(np.median(btarget)))[1]
            c = net.palette.center(k) + net.bias_offsets[li] * net.step
            net.bias_trims[li] = np.clip(
                np.round((btarget - c) / net.step),
                -net.rmax, net.rmax).astype(np.int8)
            resid_b[li] = btarget - net.biases(li)
        if (step + 1) % consolidate_every == 0 or step == steps - 1:
            for li in range(len(net.center_kids)):
                changed = np.argwhere(net.center_kids[li] != standing[li])
                for i in changed[:, 0]:
                    net.table.point(f"L{li}C{int(i)}",
                                    int(net.center_kids[li][i]), authority,
                                    "consolidate",
                                    from_kid=int(standing[li][i]))
                standing[li] = net.center_kids[li].copy()
        losses.append(net.loss(x, y))
    return losses
