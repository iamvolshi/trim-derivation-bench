"""Blind repair: detect and restore silent corruption from the record.

The bench's first repair test injured blocks through the record's
own API (repoint with reason "injury"), so restore knew the list.
Reviewers called that an undo (Dec 3, 2026): the interesting test
is corruption the record was never told about.

This module runs that test. At seal time the standing state is
consolidated and committed to an external anchor (hashes held
outside the net, the same pattern as the production head anchor).
Then live memory is corrupted silently, bypassing every API:

  A. block pointers flipped (assignments and assignment_kids
     changed consistently, so no internal inconsistency shows)
  B. pattern values altered in the live pattern array
  C. pattern index-to-KID map entries swapped, kids recomputed
  D. row center pointers flipped (center_idx and center_kids
     changed consistently)
  E. bias trim values altered (a packed metadata stream)

Detection uses only the record and the anchor: per-block standing
KIDs from the pattern ledger, standing center KIDs from the
center ledger, pattern values from record entries, and anchor
digests for the metadata streams. Repair repoints to the standing
state (ledger rows, docked authority, the scar stays), restores
pattern values from record entries, and restores metadata streams
from the sealed bundle. Zero gradient steps.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

from .roundtrip import deserialize, serialize
from .trim_derivation import TrimDerivationNet


def _digest(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


@dataclass
class Seal:
    """External anchor over the standing state, held outside the net."""

    root: str
    pattern_kids: np.ndarray          # index -> KID map at seal time
    bundle: bytes                     # sealed bundle (metadata streams)
    bundle_sha256: str
    block_standing_sha256: str        # hash of ledger standing block KIDs
    center_standing_sha256: str       # hash of ledger standing center KIDs
    pattern_values_sha256: str        # hash of live pattern array
    bias_trims_sha256: str            # hash of bias trim streams
    ledger_rows_at_seal: int = 0


def _standing_block_kids(net: TrimDerivationNet) -> dict[str, int]:
    """Last ledger KID per block: the record's standing pointers."""
    standing: dict[str, int] = {}
    for row in net.ptable.ledger:
        standing[row.neuron] = row.to_kid
    return standing


def _standing_center_kids(net: TrimDerivationNet) -> dict[str, int]:
    standing: dict[str, int] = {}
    for row in net.table.ledger:
        if row.neuron.startswith("L") and "C" in row.neuron:
            standing[row.neuron] = row.to_kid
    return standing


def _block_key(li: int, i: int, b: int) -> str:
    return f"L{li}B{i}_{b}"


def seal(net: TrimDerivationNet) -> Seal:
    """Commit the standing state to an external anchor.

    Call at a consolidation boundary (finetune ends consolidated,
    so ledger standing state equals live state). The anchor is
    returned to the caller and never stored on the net.
    """
    bundle = serialize(net)
    blocks = _standing_block_kids(net)
    centers = _standing_center_kids(net)
    block_blob = b"".join(
        f"{k}={blocks[k]};".encode() for k in sorted(blocks))
    center_blob = b"".join(
        f"{k}={centers[k]};".encode() for k in sorted(centers))
    bias_blob = b"".join(b.tobytes() for b in net.bias_trims)
    s = Seal(
        root="",
        pattern_kids=net.pattern_kids.copy(),
        bundle=bundle,
        bundle_sha256=_digest(bundle),
        block_standing_sha256=_digest(block_blob),
        center_standing_sha256=_digest(center_blob),
        pattern_values_sha256=_digest(net.patterns.tobytes()),
        bias_trims_sha256=_digest(bias_blob),
        ledger_rows_at_seal=len(net.ptable.ledger) + len(net.table.ledger),
    )
    s.root = _digest(
        s.bundle_sha256.encode(), s.block_standing_sha256.encode(),
        s.center_standing_sha256.encode(),
        s.pattern_values_sha256.encode(), s.bias_trims_sha256.encode(),
        s.pattern_kids.tobytes())
    return s


def corrupt_silently(net: TrimDerivationNet, frac: float = 0.05,
                     n_pattern_values: int = 3, n_pattern_map: int = 3,
                     n_centers: int = 25, n_bias_trims: int = 25,
                     seed: int = 41) -> dict:
    """Corrupt live memory directly. No API, no ledger rows.

    Returns the ground-truth corruption log (the repair code never
    sees it; it exists so the bench can score detection honestly).
    """
    rng = np.random.default_rng(seed)
    log: dict[str, list] = {"blocks": [], "pattern_values": [],
                            "pattern_map": [], "centers": [],
                            "bias_trims": []}
    n_patterns = len(net.patterns)
    # A. block pointers, assignments + kids consistent. The wrong
    # index must carry a different KID, so every logged corruption
    # is a real state change (two indices can share a KID when
    # their patterns are identical; swapping those changes nothing).
    for li in range(len(net.assignments)):
        a = net.assignments[li]
        for i in range(a.shape[0]):
            for b in range(a.shape[1]):
                if rng.random() < frac:
                    old = int(a[i, b])
                    wrong = int(rng.integers(0, n_patterns))
                    if (wrong != old
                            and net.pattern_kids[wrong]
                            != net.pattern_kids[old]):
                        a[i, b] = wrong
                        net.assignment_kids[li][i, b] = net.pattern_kids[wrong]
                        log["blocks"].append((li, i, b))
    # B. pattern values in the live array (distinct sites)
    sites = [(j, p) for j in range(n_patterns)
             for p in range(net.block_size)]
    for pick in rng.choice(len(sites),
                           size=min(n_pattern_values, len(sites)),
                           replace=False):
        j, pos = sites[int(pick)]
        old = int(net.patterns[j, pos])
        new = int(np.clip(old + rng.choice([-2, -1, 1, 2]),
                          -net.rmax, net.rmax))
        if new != old:
            net.patterns[j, pos] = new
            log["pattern_values"].append((j, pos))
    # C. pattern index->KID map swaps, kids recomputed consistently
    for j in rng.choice(n_patterns,
                        size=min(n_pattern_map, n_patterns),
                        replace=False):
        j = int(j)
        other = int(rng.integers(0, n_patterns))
        if other != j and net.pattern_kids[j] != net.pattern_kids[other]:
            net.pattern_kids[j] = net.pattern_kids[other]
            log["pattern_map"].append(j)
    if log["pattern_map"]:
        for li in range(len(net.assignments)):
            net.assignment_kids[li] = net.pattern_kids[net.assignments[li]]
    # D. row center pointers, idx + kids consistent (distinct rows)
    kid_by_idx = net._kid_by_idx
    idx_list = sorted(kid_by_idx)
    rows = [(li, i) for li in range(len(net.center_idx))
            for i in range(len(net.center_idx[li]))]
    for pick in rng.choice(len(rows), size=min(n_centers, len(rows)),
                           replace=False):
        li, i = rows[int(pick)]
        old_idx = int(net.center_idx[li][i])
        wrong_idx = int(idx_list[rng.integers(0, len(idx_list))])
        if wrong_idx != old_idx:
            net.center_idx[li][i] = wrong_idx
            net.center_kids[li][i] = kid_by_idx[wrong_idx]
            log["centers"].append((li, i))
    # E. bias trim values (packed metadata stream, distinct sites)
    bias_sites = [(li, i) for li in range(len(net.bias_trims))
                  for i in range(len(net.bias_trims[li]))]
    for pick in rng.choice(len(bias_sites),
                           size=min(n_bias_trims, len(bias_sites)),
                           replace=False):
        li, i = bias_sites[int(pick)]
        old = int(net.bias_trims[li][i])
        new = int(np.clip(old + rng.choice([-2, -1, 1, 2]),
                          -net.rmax, net.rmax))
        if new != old:
            net.bias_trims[li][i] = new
            log["bias_trims"].append((li, i))
    return log


@dataclass
class Findings:
    blocks: list = field(default_factory=list)        # (li, i, b)
    pattern_values: list = field(default_factory=list)  # pattern idx
    pattern_map: list = field(default_factory=list)   # pattern idx
    centers: list = field(default_factory=list)       # (li, i)
    bias_trims: list = field(default_factory=list)    # (li, i)
    verify_ms: float = 0.0


def verify(net: TrimDerivationNet, s: Seal) -> Findings:
    """Detect corruption from the record + anchor only."""
    t0 = time.perf_counter()
    f = Findings()
    # pattern map: anchor-committed index->KID map
    f.pattern_map = [int(j) for j in np.argwhere(
        net.pattern_kids != s.pattern_kids).ravel()]
    # pattern values: record entries are the truth
    for j in range(len(net.patterns)):
        kid = int(s.pattern_kids[j])
        record_pat = np.asarray(net.ptable.entries[kid - 1].pattern,
                                dtype=np.int8)
        if not np.array_equal(net.patterns[j], record_pat):
            f.pattern_values.append(j)
    # block pointers: ledger standing KIDs vs live assignments,
    # scored through the sealed pattern map so map corruption does
    # not masquerade as block corruption
    standing_blocks = _standing_block_kids(net)
    for li in range(len(net.assignments)):
        expected_kids = s.pattern_kids[net.assignments[li]]
        for i in range(expected_kids.shape[0]):
            for b in range(expected_kids.shape[1]):
                want = standing_blocks.get(_block_key(li, i, b))
                if want is not None and int(expected_kids[i, b]) != want:
                    f.blocks.append((li, i, b))
    # row centers: center ledger standing KIDs vs live kids
    standing_centers = _standing_center_kids(net)
    for li in range(len(net.center_kids)):
        for i in range(len(net.center_kids[li])):
            want = standing_centers.get(f"L{li}C{i}")
            if want is not None and int(net.center_kids[li][i]) != want:
                f.centers.append((li, i))
    # bias trims: anchor digest, localized against the sealed bundle
    bias_blob = b"".join(b.tobytes() for b in net.bias_trims)
    if _digest(bias_blob) != s.bias_trims_sha256:
        sealed_net = deserialize(s.bundle)
        for li in range(len(net.bias_trims)):
            diff = np.argwhere(
                net.bias_trims[li] != sealed_net.bias_trims[li]).ravel()
            f.bias_trims.extend((li, int(i)) for i in diff)
    f.verify_ms = (time.perf_counter() - t0) * 1000.0
    return f


def repair(net: TrimDerivationNet, s: Seal, f: Findings,
           dock: float = 0.6) -> float:
    """Restore standing state. Returns repair milliseconds.

    Block and center pointers repoint through the ledger (reason
    "blind-restore", authority docked: the scar stays). Pattern
    values restore from record entries. Bias trims restore from
    the sealed bundle. Zero gradient steps.
    """
    t0 = time.perf_counter()
    # pattern map first: block kids derive from it
    if f.pattern_map:
        net.pattern_kids = s.pattern_kids.copy()
        for li in range(len(net.assignments)):
            net.assignment_kids[li] = net.pattern_kids[net.assignments[li]]
    # pattern values from record entries
    for j in f.pattern_values:
        kid = int(s.pattern_kids[j])
        net.patterns[j] = np.asarray(
            net.ptable.entries[kid - 1].pattern, dtype=np.int8)
        net.pattern_shadow[j] = net.patterns[j].astype(np.float64)
    # blocks: repoint to ledger standing KIDs
    standing_blocks = _standing_block_kids(net)
    kid_to_idx = {int(k): j for j, k in enumerate(s.pattern_kids)}
    for li, i, b in f.blocks:
        want_kid = standing_blocks[_block_key(li, i, b)]
        net.repoint_block(li, i, b, kid_to_idx[want_kid],
                          6.0 * dock, reason="blind-restore")
    # centers: repoint to ledger standing KIDs
    standing_centers = _standing_center_kids(net)
    idx_by_kid = {kid: idx for idx, kid in net._kid_by_idx.items()}
    for li, i in f.centers:
        want_kid = standing_centers[f"L{li}C{i}"]
        old_kid = int(net.center_kids[li][i])
        net.table.point(f"L{li}C{i}", want_kid, 6.0 * dock,
                        "blind-restore", from_kid=old_kid)
        net.center_kids[li][i] = want_kid
        net.center_idx[li][i] = idx_by_kid[want_kid]
    # bias trims from the sealed bundle
    if f.bias_trims:
        sealed_net = deserialize(s.bundle)
        for li, i in f.bias_trims:
            net.bias_trims[li][i] = sealed_net.bias_trims[li][i]
    return (time.perf_counter() - t0) * 1000.0


def run_blind_repair(net: TrimDerivationNet, x, y,
                     corrupt_kwargs: dict | None = None) -> dict:
    """Seal, corrupt silently, detect, repair, score. All measured."""
    before = net.loss(x, y)
    s = seal(net)
    clean_findings = verify(net, s)
    clean_fp = (len(clean_findings.blocks) + len(clean_findings.centers)
                + len(clean_findings.pattern_values)
                + len(clean_findings.pattern_map)
                + len(clean_findings.bias_trims))
    log = corrupt_silently(net, **(corrupt_kwargs or {}))
    corrupted_loss = net.loss(x, y)
    f = verify(net, s)
    repair_ms = repair(net, s, f)
    restored = net.loss(x, y)
    after = verify(net, s)

    truth_blocks = set(log["blocks"])
    found_blocks = set(f.blocks)
    truth_centers = set(log["centers"])
    found_centers = set(f.centers)
    truth_bias = set(log["bias_trims"])
    found_bias = set(f.bias_trims)
    truth_pvals = {j for j, _ in log["pattern_values"]}
    found_pvals = set(f.pattern_values)
    truth_pmap = set(log["pattern_map"])
    found_pmap = set(f.pattern_map)

    def _score(truth: set, found: set) -> dict:
        return {
            "corrupted": len(truth),
            "detected": len(truth & found),
            "missed": len(truth - found),
            "false_positives": len(found - truth),
        }

    total_corrupted = (len(truth_blocks) + len(truth_centers)
                       + len(truth_bias) + len(truth_pvals)
                       + len(truth_pmap))
    total_detected = (len(truth_blocks & found_blocks)
                      + len(truth_centers & found_centers)
                      + len(truth_bias & found_bias)
                      + len(truth_pvals & found_pvals)
                      + len(truth_pmap & found_pmap))
    return {
        "loss_before": before,
        "loss_corrupted": corrupted_loss,
        "loss_restored": restored,
        "exact": bool(abs(restored - before) < 1e-12),
        "clean_false_positives": clean_fp,
        "blocks": _score(truth_blocks, found_blocks),
        "centers": _score(truth_centers, found_centers),
        "bias_trims": _score(truth_bias, found_bias),
        "pattern_values": _score(truth_pvals, found_pvals),
        "pattern_map": _score(truth_pmap, found_pmap),
        "total_corrupted": total_corrupted,
        "total_detected": total_detected,
        "detection_rate": (total_detected / total_corrupted
                           if total_corrupted else 1.0),
        "verify_ms": f.verify_ms,
        "repair_ms": repair_ms,
        "post_repair_findings": (len(after.blocks) + len(after.centers)
                                 + len(after.pattern_values)
                                 + len(after.pattern_map)
                                 + len(after.bias_trims)),
        "anchor_root": s.root[:16],
        "sealed_bundle_bytes": len(s.bundle),
        "gradient_steps": 0,
    }
