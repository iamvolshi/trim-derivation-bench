"""Training trim derivation: cluster, assign, fine-tune under the codebook.

Two stages, same honest recipe as the aggregate trainer (backprop on
materialized values, error feedback so sub-neighborhood updates
accumulate):

1. Train the aggregate (centers + stored 3-bit trims).
2. Cluster the trained trim blocks into patterns, mint the patterns
   into the record, point every block at its nearest pattern. The
   loss right after assignment is the pure quantization cost.
3. Fine-tune under the constraint: targets come from gradients,
   rows re-decompose into center + offset, target trims reassign to
   patterns, residuals recompute. Patterns themselves learn at
   consolidation: a changed pattern is a new record entry, blocks
   repoint, ledger rows land. Dead patterns reseed onto the worst-
   served blocks. Nothing in the record is ever edited.
"""

from __future__ import annotations

import copy

import numpy as np

from .aggregate import AggregateNet
from .table import WeightTable
from .train import _grads
from .train_aggregate import train_aggregate
from .trim_derivation import (TrimDerivationNet, _assign_l2,
                              _assign_with_residual, _residuals_for)


def train_stage1(widths, x, y, steps: int = 1000, lr: float = 0.02) -> AggregateNet:
    table = WeightTable()
    net = AggregateNet(widths, table, seed=11)
    train_aggregate(net, x, y, steps=steps, lr=lr)
    return net


def build_from_snapshot(agg: AggregateNet, block_size: int, n_patterns: int,
                        residual_mode: str | None = None,
                        seed: int = 5, sub_block: int | None = None,
                        n_sub_patterns: int = 16) -> TrimDerivationNet:
    """Deep-copy the aggregate snapshot, cluster its trims, assign."""
    snap = copy.deepcopy(agg)
    net = TrimDerivationNet(snap, block_size, n_patterns,
                            residual_mode=residual_mode, seed=seed,
                            sub_block=sub_block,
                            n_sub_patterns=n_sub_patterns)
    net.build_patterns()
    return net


def _decompose_rows(net: TrimDerivationNet, med: np.ndarray):
    pal = net.palette
    k = np.clip(np.round((med - pal.origin) / pal.coarse_step),
                0, pal.size - 1).astype(np.int64)
    c = np.round(pal.origin + k * pal.coarse_step, 10)
    off = np.clip(np.round((med - c) / net.step),
                  -net.rmax, net.rmax).astype(np.int8)
    return k, off, c + off.astype(np.float64) * net.step


def _target_blocks(net: TrimDerivationNet, li: int,
                   target_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target trims for a layer, blocked. Returns (blocks, eff_centers)."""
    med = np.median(target_w, axis=1)
    k, off, eff_c = _decompose_rows(net, med)
    net.center_idx[li] = k
    net.center_offsets[li] = off
    net.center_kids[li] = np.array(
        [net.mint_center(float(m), 6.0)[1] for m in med], dtype=np.int64)
    t = np.clip(np.round((target_w - eff_c[:, None]) / net.step),
                -net.rmax, net.rmax)
    return net._blocks_of(t.astype(np.int8)), eff_c


def _assign_layer(net: TrimDerivationNet, li: int, blocks: np.ndarray) -> None:
    flat = blocks.reshape(-1, net.block_size)
    if net.sub_block:
        # two rounds: top given sub correction, subs given top, top again
        corr = net.sub_correction(li).reshape(blocks.shape)
        a = _assign_l2((blocks - corr).reshape(-1, net.block_size),
                       net.patterns)
        for _ in range(2):
            top = net.patterns[a].reshape(blocks.shape)
            resid = blocks.astype(np.int16) - top.astype(np.int16)
            sa = _assign_l2(net._subs_of(resid).reshape(-1, net.sub_block),
                            net.subpatterns)
            net.sub_assignments[li] = sa.reshape(blocks.shape[0], -1)
            net.sub_assignment_kids[li] = net.subpattern_kids[
                net.sub_assignments[li]]
            corr = net.sub_correction(li).reshape(blocks.shape)
            a = _assign_l2((blocks - corr).reshape(-1, net.block_size),
                           net.patterns)
        top = net.patterns[a].reshape(blocks.shape)
        resid = blocks.astype(np.int16) - top.astype(np.int16)
        sa = _assign_l2(net._subs_of(resid).reshape(-1, net.sub_block),
                        net.subpatterns)
        net.sub_assignments[li] = sa.reshape(blocks.shape[0], -1)
        net.sub_assignment_kids[li] = net.subpattern_kids[
            net.sub_assignments[li]]
    elif net.residual_mode:
        a, r = _assign_with_residual(flat, net.patterns, net.residual_mode)
        net.residuals[li] = r.reshape(blocks.shape[0], -1)
    else:
        a = _assign_l2(flat, net.patterns)
    net.assignments[li] = a.reshape(blocks.shape[0], blocks.shape[1])
    net.assignment_kids[li] = net.pattern_kids[net.assignments[li]]


def _fit_blocks(net: TrimDerivationNet, targets: list[np.ndarray]):
    """Target blocks minus whatever the other layers already carry."""
    all_blocks = np.concatenate(
        [t.reshape(-1, net.block_size) for t in targets], axis=0).astype(np.float64)
    if net.residual_mode:
        all_resid = np.concatenate(
            [r.reshape(-1, net.block_size) for r in net.residuals],
            axis=0).astype(np.float64)
        return all_blocks, all_blocks - all_resid, all_resid
    if net.sub_block:
        corr = np.concatenate(
            [net.sub_correction(li).reshape(-1, net.block_size)
             for li in range(len(targets))], axis=0).astype(np.float64)
        return all_blocks, all_blocks - corr, corr
    return all_blocks, all_blocks, None


def _ema_patterns(net: TrimDerivationNet, targets: list[np.ndarray],
                  authority: float = 6.0, alpha: float = 0.2) -> None:
    """Per-step EMA codeword update.

    Shadow patterns move a fraction alpha toward the mean of their
    assigned target blocks every step, so codewords track the
    drifting targets instead of lurching at consolidation. The
    materialized pattern is the rounded shadow; a changed rounded
    pattern mints a new record entry immediately (dedup makes
    re-mints cheap), while ledger rows land at consolidation.
    """
    _all_blocks, fit, _extra = _fit_blocks(net, targets)
    all_assign = np.concatenate(
        [a.ravel() for a in net.assignments], axis=0)
    p = len(net.patterns)
    counts = np.bincount(all_assign, minlength=p)
    sums = np.zeros((p, net.block_size))
    np.add.at(sums, all_assign, fit)
    live = counts > 0
    net.pattern_shadow[live] = ((1.0 - alpha) * net.pattern_shadow[live]
                                + alpha * (sums[live] / counts[live, None]))
    new_pats = np.clip(np.round(net.pattern_shadow),
                       -net.rmax, net.rmax).astype(np.int8)
    changed = np.argwhere((new_pats != net.patterns).any(axis=1)).ravel()
    for j in changed:
        net.patterns[j] = new_pats[j]
        net.pattern_kids[j] = net.ptable.mint(
            new_pats[j], authority=authority, origin="consolidate")
    if changed.size:
        for li in range(len(net.assignments)):
            net.assignment_kids[li] = net.pattern_kids[net.assignments[li]]


def _reseed_dead(net: TrimDerivationNet, targets: list[np.ndarray],
                 authority: float = 6.0) -> None:
    """Dead patterns take over the worst-served target blocks."""
    all_blocks, fit, extra = _fit_blocks(net, targets)
    all_assign = np.concatenate(
        [a.ravel() for a in net.assignments], axis=0)
    p = len(net.patterns)
    counts = np.bincount(all_assign, minlength=p)
    dead = [j for j in range(p) if counts[j] == 0]
    if dead:
        eff = net.patterns[all_assign].astype(np.float64)
        if extra is not None:
            eff = eff + extra
        err = ((all_blocks - np.clip(eff, -net.rmax, net.rmax)) ** 2).sum(axis=1)
        worst = np.argsort(-err)
        used = set()
        for j in dead:
            pick = next(int(w) for w in worst if int(w) not in used)
            used.add(pick)
            net.pattern_shadow[j] = fit[pick]
            new_pat = np.clip(np.round(fit[pick]), -net.rmax, net.rmax)
            net.patterns[j] = new_pat.astype(np.int8)
            net.pattern_kids[j] = net.ptable.mint(
                new_pat, authority=authority, origin="reseed")
    if net.sub_block:
        _reseed_dead_subs(net, targets, authority=authority)


def _sub_fit(net: TrimDerivationNet, targets: list[np.ndarray]):
    resid_subs, sub_assign = [], []
    for li, t in enumerate(targets):
        top = net.patterns[net.assignments[li]]
        resid = t.astype(np.int16) - top.astype(np.int16)
        resid_subs.append(net._subs_of(resid).reshape(-1, net.sub_block))
        sub_assign.append(net.sub_assignments[li].ravel())
    subs = np.concatenate(resid_subs, axis=0).astype(np.float64)
    sa = np.concatenate(sub_assign, axis=0)
    return subs, sa


def _ema_subpatterns(net: TrimDerivationNet, targets: list[np.ndarray],
                     authority: float = 6.0, alpha: float = 0.2) -> None:
    """Per-step EMA update for sub patterns on residual sub-blocks."""
    subs, sa = _sub_fit(net, targets)
    sp = len(net.subpatterns)
    counts = np.bincount(sa, minlength=sp)
    sums = np.zeros((sp, net.sub_block))
    np.add.at(sums, sa, subs)
    live = counts > 0
    net.sub_shadow[live] = ((1.0 - alpha) * net.sub_shadow[live]
                            + alpha * (sums[live] / counts[live, None]))
    new_pats = np.clip(np.round(net.sub_shadow), -1, 1).astype(np.int8)
    changed = np.argwhere((new_pats != net.subpatterns).any(axis=1)).ravel()
    for j in changed:
        net.subpatterns[j] = new_pats[j]
        net.subpattern_kids[j] = net.sub_table.mint(
            new_pats[j], authority=authority, origin="consolidate")
    if changed.size:
        for li in range(len(net.sub_assignments)):
            net.sub_assignment_kids[li] = net.subpattern_kids[
                net.sub_assignments[li]]


def _reseed_dead_subs(net: TrimDerivationNet, targets: list[np.ndarray],
                      authority: float = 6.0) -> None:
    subs, sa = _sub_fit(net, targets)
    sp = len(net.subpatterns)
    counts = np.bincount(sa, minlength=sp)
    dead = [j for j in range(sp) if counts[j] == 0]
    if not dead:
        return
    eff = net.subpatterns[sa].astype(np.float64)
    err = ((subs - eff) ** 2).sum(axis=1)
    worst = np.argsort(-err)
    used = set()
    for j in dead:
        pick = next(int(w) for w in worst if int(w) not in used)
        used.add(pick)
        net.sub_shadow[j] = subs[pick]
        new_pat = np.clip(np.round(subs[pick]), -1, 1)
        net.subpatterns[j] = new_pat.astype(np.int8)
        net.subpattern_kids[j] = net.sub_table.mint(
            new_pat, authority=authority, origin="reseed")


def _consolidate(net: TrimDerivationNet, targets: list[np.ndarray],
                 standing_center_kids, standing_block_kids,
                 standing_sub_kids=None,
                 authority: float = 6.0) -> None:
    _reseed_dead(net, targets, authority=authority)
    for li in range(len(net.assignments)):
        _assign_layer(net, li, targets[li])
    for li in range(len(net.center_kids)):
        changed = np.argwhere(net.center_kids[li] != standing_center_kids[li])
        for i in changed[:, 0]:
            net.table.point(f"L{li}C{int(i)}", int(net.center_kids[li][i]),
                            authority, "consolidate",
                            from_kid=int(standing_center_kids[li][i]))
    for li in range(len(net.assignment_kids)):
        changed = np.argwhere(net.assignment_kids[li] != standing_block_kids[li])
        for i, b in changed:
            net.ptable.point(f"L{li}B{int(i)}_{int(b)}",
                             int(net.assignment_kids[li][i, b]), authority,
                             "consolidate",
                             from_kid=int(standing_block_kids[li][i, b]))
    if net.sub_block and standing_sub_kids is not None:
        for li in range(len(net.sub_assignment_kids)):
            changed = np.argwhere(
                net.sub_assignment_kids[li] != standing_sub_kids[li])
            for i, s in changed:
                net.sub_table.point(f"L{li}S{int(i)}_{int(s)}",
                                    int(net.sub_assignment_kids[li][i, s]),
                                    authority, "consolidate",
                                    from_kid=int(standing_sub_kids[li][i, s]))


def finetune(net: TrimDerivationNet, x, y, steps: int = 1000,
             lr: float = 0.02, authority: float = 6.0,
             consolidate_every: int = 10) -> list[float]:
    losses = []
    resid_w = [np.zeros(t.shape) for t in net._agg_trims]
    resid_b = [np.zeros(b.shape) for b in net.bias_trims]
    standing_c = [c.copy() for c in net.center_kids]
    standing_b = [k.copy() for k in net.assignment_kids]
    standing_s = [k.copy() for k in net.sub_assignment_kids]
    targets: list[np.ndarray] = []
    for step in range(steps):
        weights = [net.weights(li) for li in range(len(net.assignments))]
        biases = [net.biases(li) for li in range(len(net.assignments))]
        gw, gb = _grads(net.widths, weights, biases, x, y)
        targets = []
        target_weights = []
        for li in range(len(net.assignments)):
            raw = weights[li] + resid_w[li] - lr * np.clip(gw[li], -1.0, 1.0)
            target = np.clip(raw, -8.0, 8.0)
            target_weights.append(target)
            blocks, _ = _target_blocks(net, li, target)
            targets.append(blocks)
            _assign_layer(net, li, blocks)
        # codewords track the targets every step, then blocks
        # reassign against the moved codewords
        _ema_patterns(net, targets, authority=authority)
        if net.sub_block:
            _ema_subpatterns(net, targets, authority=authority)
        for li in range(len(net.assignments)):
            _assign_layer(net, li, targets[li])
            resid_w[li] = target_weights[li] - net.weights(li)
            braw = biases[li] + resid_b[li] - lr * np.clip(gb[li], -1.0, 1.0)
            btarget = np.clip(braw, -8.0, 8.0)
            k, kid = net.mint_center(float(np.median(btarget)), authority)
            net.bias_idx[li] = k
            net.bias_kids[li] = kid
            net.bias_offsets[li] = net.palette.decompose(
                float(np.median(btarget)))[1]
            c = net.palette.center(k) + net.bias_offsets[li] * net.step
            net.bias_trims[li] = np.clip(
                np.round((btarget - c) / net.step),
                -net.rmax, net.rmax).astype(np.int8)
            resid_b[li] = btarget - net.biases(li)
        if (step + 1) % consolidate_every == 0 or step == steps - 1:
            _consolidate(net, targets, standing_c, standing_b, standing_s,
                         authority=authority)
            # consolidation moved the materialized weights; error
            # feedback must be recomputed against the new weights or
            # the consolidation jump gets counted twice next step
            for li in range(len(net.assignments)):
                resid_w[li] = target_weights[li] - net.weights(li)
            standing_c = [c.copy() for c in net.center_kids]
            standing_b = [k.copy() for k in net.assignment_kids]
            standing_s = [k.copy() for k in net.sub_assignment_kids]
        losses.append(net.loss(x, y))
    return losses
