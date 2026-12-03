"""Trim derivation: patterns of trims as table entries.

The aggregate stores a 3-bit trim per connection. Against float32
that caps storage at 90.625% smaller no matter how wide the net
gets: the trim stream itself is the floor. Darren's recursion,
applied one level deeper (Dec 3, 2026): the trims get the same
treatment the weights got. A block of trims becomes a pattern, the
pattern is minted once into the record as a KID'd entry, and each
block of connections holds only a pointer to its pattern.

    weight = derived center(pointer) + row offset * step
             + pattern(block pointer)[j] * step   (+ residual)

Data layer: pattern entries, born once, never edited. When fine-
tuning wants a pattern changed, a new entry is minted and blocks
repoint; the old entry stays in the record. Metadata layer: one
pattern pointer per block of connections. Moves change pointers
only, and every pointer change is a ledger row, same discipline as
the center record.

Residual variant (the recursion one level deeper): a per-connection
residual corrects the pattern, 1 bit ({0,+1}) or ternary 2 bits
({-1,0,+1}). Two-level variant: a coarse block pattern plus
sub-block pattern pointers correcting it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from .aggregate import AggregateNet
from .hybrid import pack_indices
from .table import LedgerRow, WeightTable


@dataclass
class PatternEntry:
    """One trim pattern in the record, born registered."""

    kid: int
    pattern: tuple[int, ...]  # trim values, length = block size
    authority: float
    k_born: int
    origin: str  # "cluster", "consolidate", "reseed"
    uses: int = 0


class PatternTable:
    """Append-only pattern entries plus the pointing ledger.

    Mirrors WeightTable's discipline for vector entries: dedup by
    exact pattern, entries never edited or deleted, pointing is a
    ledger row.
    """

    def __init__(self, block_size: int, value_bits: int = 3) -> None:
        self.block_size = block_size
        self.value_bits = value_bits
        self.entries: list[PatternEntry] = []
        self.ledger: list[LedgerRow] = []
        self.k = 0
        self._by_pattern: dict[bytes, int] = {}

    def _tick(self) -> int:
        self.k += 1
        return self.k

    def mint(self, pattern, authority: float = 6.0,
             origin: str = "cluster") -> int:
        pat = tuple(int(v) for v in pattern)
        key = np.asarray(pat, dtype=np.int8).tobytes()
        if key in self._by_pattern:
            return self._by_pattern[key]
        kid = len(self.entries) + 1
        self.entries.append(PatternEntry(kid=kid, pattern=pat,
                                         authority=authority,
                                         k_born=self._tick(),
                                         origin=origin))
        self._by_pattern[key] = kid
        return kid

    def point(self, block: str, to_kid: int, authority: float,
              reason: str, from_kid: int | None = None) -> LedgerRow:
        row = LedgerRow(k=self._tick(), neuron=block, from_kid=from_kid,
                        to_kid=to_kid, authority=authority, reason=reason)
        self.ledger.append(row)
        if from_kid is not None:
            self.entries[from_kid - 1].uses -= 1
        self.entries[to_kid - 1].uses += 1
        return row

    def storage_bytes(self) -> dict[str, int]:
        """Mirror WeightTable: packed values, record form, ledger."""
        packed = (len(self.entries) * self.block_size * self.value_bits + 7) // 8
        # record form: int8 per trim + kid(8) + authority(8) + k_born(8)
        record = len(self.entries) * (self.block_size + 24)
        ledger = len(self.ledger) * 40
        return {"values_packed": packed, "with_record": record,
                "ledger": ledger}


def _bits_for(n: int) -> int:
    bits = 0
    while (1 << bits) < n:
        bits += 1
    return max(bits, 1)


def cluster_blocks(blocks: np.ndarray, n_patterns: int, seed: int = 5,
                   iters: int = 30, clip: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Discrete k-means on trim blocks.

    Patterns are integer trim vectors: each Lloyd update rounds the
    cluster mean back onto the trim grid. Returns (patterns,
    assignments). Deterministic given the seed.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    n_blocks, bsize = blocks.shape
    p = int(min(n_patterns, n_blocks))
    rng = np.random.default_rng(seed)
    # k-means++ style seeding
    centers = [blocks[int(rng.integers(0, n_blocks))]]
    d2 = ((blocks - centers[0]) ** 2).sum(axis=1)
    for _ in range(p - 1):
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        idx = int(rng.choice(n_blocks, p=probs))
        centers.append(blocks[idx])
        d2 = np.minimum(d2, ((blocks - blocks[idx]) ** 2).sum(axis=1))
    patterns = np.clip(np.round(np.array(centers)), -clip, clip)
    assign = np.zeros(n_blocks, dtype=np.int64)
    for _ in range(iters):
        new_assign = _assign_l2(blocks, patterns)
        new_patterns = patterns.copy()
        for j in range(p):
            members = blocks[new_assign == j]
            if len(members):
                new_patterns[j] = np.clip(np.round(members.mean(axis=0)), -clip, clip)
        if np.array_equal(new_assign, assign) and np.array_equal(new_patterns, patterns):
            assign = new_assign
            patterns = new_patterns
            break
        assign, patterns = new_assign, new_patterns
    return patterns.astype(np.int8), assign


def _assign_l2(blocks: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Nearest pattern by squared L2, chunked matmul."""
    b = np.asarray(blocks, dtype=np.float32)
    pat = np.asarray(patterns, dtype=np.float32)
    pat_sq = (pat ** 2).sum(axis=1)
    out = np.empty(len(b), dtype=np.int64)
    for s in range(0, len(b), 8192):
        chunk = b[s:s + 8192]
        d2 = (chunk ** 2).sum(axis=1)[:, None] + pat_sq[None, :] - 2.0 * chunk @ pat.T
        out[s:s + 8192] = np.argmin(d2, axis=1)
    return out


def _residual_err(d: np.ndarray, pat: np.ndarray, mode: str) -> np.ndarray:
    """Squared error after best residual, elementwise. d = t - p."""
    if mode == "ternary":
        return np.maximum(np.abs(d) - 1.0, 0.0) ** 2
    if mode == "bit1":
        err = np.minimum(d ** 2, (d - 1.0) ** 2)
        return np.where(pat >= 3.0, d ** 2, err)
    raise ValueError(f"unknown residual mode {mode!r}")


def _residuals_for(t: np.ndarray, chosen: np.ndarray, mode: str) -> np.ndarray:
    dd = t - chosen
    if mode == "ternary":
        return np.clip(np.round(dd), -1, 1).astype(np.int8)
    if mode == "bit1":
        r = (np.abs(dd - 1.0) < np.abs(dd)).astype(np.int8)
        return np.where(chosen >= 3.0, 0, r).astype(np.int8)
    raise ValueError(f"unknown residual mode {mode!r}")


def _assign_with_residual(blocks: np.ndarray, patterns: np.ndarray,
                          mode: str, topk: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Nearest pattern when a per-connection residual may correct it.

    mode "bit1": residual in {0,+1}; "ternary": residual in {-1,0,+1}.
    Candidates are the top-k patterns by plain L2 (matmul), scored
    exactly under the residual rule. Returns (assignments, residuals).
    """
    t = np.asarray(blocks, dtype=np.float32)
    pat = np.asarray(patterns, dtype=np.float32)
    pat_sq = (pat ** 2).sum(axis=1)
    assign = np.empty(len(t), dtype=np.int64)
    resid = np.zeros_like(t, dtype=np.int8)
    k = int(min(topk, len(pat)))
    for s in range(0, len(t), 4096):
        chunk = t[s:s + 4096]
        d2 = (chunk ** 2).sum(axis=1)[:, None] + pat_sq[None, :] - 2.0 * chunk @ pat.T
        cand = np.argpartition(d2, k - 1, axis=1)[:, :k]       # (c, k)
        cand_pat = pat[cand]                                   # (c, k, B)
        err = _residual_err(chunk[:, None, :] - cand_pat, cand_pat, mode)
        pick = np.argmin(err.sum(axis=2), axis=1)
        a = cand[np.arange(len(chunk)), pick]
        assign[s:s + 4096] = a
        resid[s:s + 4096] = _residuals_for(chunk, pat[a], mode)
    return assign, resid


class TrimDerivationNet:
    """Aggregate centers + pattern-derived trims.

    Built from a trained AggregateNet snapshot: centers, offsets,
    and biases carry over; the per-connection trims are replaced by
    pattern pointers (plus optional residuals). The center record
    (WeightTable) is shared with the snapshot the caller copied.
    """

    def __init__(self, agg: AggregateNet, block_size: int,
                 n_patterns: int, residual_mode: str | None = None,
                 seed: int = 5, sub_block: int | None = None,
                 n_sub_patterns: int = 16) -> None:
        self.widths = agg.widths
        self.table: WeightTable = agg.table
        self.palette = agg.palette
        self.step = agg.step
        self.rmax = agg.rmax
        self.block_size = int(block_size)
        self.n_patterns = int(n_patterns)
        self.residual_mode = residual_mode
        self.seed = seed
        # two-level variant: coarse block pattern + sub-block pattern
        # corrections (values -1..+1). Patterns of patterns.
        self.sub_block = sub_block
        self.n_sub_patterns = int(n_sub_patterns)
        if sub_block is not None:
            assert self.block_size % sub_block == 0
            assert residual_mode is None, "two-level replaces residuals"
        self.sub_table = (PatternTable(sub_block, value_bits=2)
                          if sub_block else None)
        self.subpatterns = np.zeros((0, sub_block or 0), dtype=np.int8)
        self.subpattern_kids = np.zeros(0, dtype=np.int64)
        self.sub_assignments: list[np.ndarray] = []  # (fan_out, n_subs)
        self.sub_assignment_kids: list[np.ndarray] = []
        self.center_idx = [c.copy() for c in agg.center_idx]
        self.center_kids = [c.copy() for c in agg.center_kids]
        self.center_offsets = [c.copy() for c in agg.center_offsets]
        self.bias_idx = list(agg.bias_idx)
        self.bias_kids = list(agg.bias_kids)
        self.bias_offsets = list(agg.bias_offsets)
        self.bias_trims = [b.copy() for b in agg.bias_trims]
        self._kid_by_idx: dict[int, int] = dict(agg._kid_by_idx)
        self.ptable = PatternTable(self.block_size)
        self.patterns = np.zeros((0, self.block_size), dtype=np.int8)
        self.pattern_kids = np.zeros(0, dtype=np.int64)
        # float shadow patterns: optimizer state for EMA codeword
        # updates, discarded at inference like error-feedback state
        self.pattern_shadow = np.zeros((0, self.block_size))
        self.sub_shadow = np.zeros((0, sub_block or 0))
        self.assignments: list[np.ndarray] = []   # (fan_out, n_blocks)
        self.assignment_kids: list[np.ndarray] = []
        self.residuals: list[np.ndarray] = []     # (fan_out, padded fan_in)
        self._agg_trims = [t.copy() for t in agg.trims]

    # -- block geometry -------------------------------------------------
    def _padded(self, fan_in: int) -> int:
        return int(np.ceil(fan_in / self.block_size)) * self.block_size

    def _blocks_of(self, trims: np.ndarray) -> np.ndarray:
        fan_out, fan_in = trims.shape
        padded = self._padded(fan_in)
        if padded != fan_in:
            trims = np.pad(trims, ((0, 0), (0, padded - fan_in)))
        return trims.reshape(fan_out, padded // self.block_size, self.block_size)

    def _all_blocks(self, trims_list) -> np.ndarray:
        parts = [self._blocks_of(t).reshape(-1, self.block_size)
                 for t in trims_list]
        return np.concatenate(parts, axis=0)

    def _subs_of(self, blocks: np.ndarray) -> np.ndarray:
        """(..., B) blocks -> (..., B//SB, SB) sub-blocks."""
        shape = blocks.shape[:-1] + (self.block_size // self.sub_block,
                                     self.sub_block)
        return blocks.reshape(shape)

    def sub_correction(self, li: int) -> np.ndarray:
        """Per-connection sub-pattern correction, padded shape."""
        fan_out = self._agg_trims[li].shape[0]
        corr = self.subpatterns[self.sub_assignments[li]]
        return corr.reshape(fan_out, -1)

    # -- build: cluster, mint, assign -----------------------------------
    def build_patterns(self, authority: float = 6.0) -> None:
        blocks = self._all_blocks(self._agg_trims)
        patterns, _ = cluster_blocks(blocks, self.n_patterns, seed=self.seed)
        self.patterns = patterns
        self.pattern_shadow = patterns.astype(np.float64)
        self.pattern_kids = np.array(
            [self.ptable.mint(p, authority=authority, origin="cluster")
             for p in patterns], dtype=np.int64)
        self._assign_all(self._agg_trims, authority=authority, reason="birth")
        if self.sub_block:
            self._build_subpatterns(authority=authority)

    def _build_subpatterns(self, authority: float = 6.0) -> None:
        """Cluster the residual sub-blocks the top patterns leave."""
        resid_blocks = []
        for li, trims in enumerate(self._agg_trims):
            blks = self._blocks_of(trims)
            top = self.patterns[self.assignments[li]]
            resid = np.clip(blks.astype(np.int16) - top.astype(np.int16),
                            -1, 1).astype(np.int8)
            resid_blocks.append(self._subs_of(resid).reshape(-1, self.sub_block))
        subs = np.concatenate(resid_blocks, axis=0)
        patterns, _ = cluster_blocks(subs, self.n_sub_patterns,
                                     seed=self.seed, clip=1)
        self.subpatterns = patterns
        self.sub_shadow = patterns.astype(np.float64)
        self.subpattern_kids = np.array(
            [self.sub_table.mint(p, authority=authority, origin="cluster")
             for p in patterns], dtype=np.int64)
        self.sub_assignments, self.sub_assignment_kids = [], []
        for li, trims in enumerate(self._agg_trims):
            blks = self._blocks_of(trims)
            top = self.patterns[self.assignments[li]]
            resid = np.clip(blks.astype(np.int16) - top.astype(np.int16),
                            -1, 1).astype(np.int8)
            sblks = self._subs_of(resid)
            a = _assign_l2(sblks.reshape(-1, self.sub_block), self.subpatterns)
            a = a.reshape(sblks.shape[0], -1)
            self.sub_assignments.append(a)
            kids = self.subpattern_kids[a]
            self.sub_assignment_kids.append(kids.copy())
            for i in range(a.shape[0]):
                for s in range(a.shape[1]):
                    self.sub_table.point(f"L{li}S{i}_{s}", int(kids[i, s]),
                                         authority, "birth")

    def _assign_all(self, trims_list, authority: float, reason: str) -> None:
        self.assignments, self.assignment_kids, self.residuals = [], [], []
        for li, trims in enumerate(trims_list):
            blks = self._blocks_of(trims)
            flat = blks.reshape(-1, self.block_size)
            if self.residual_mode:
                a, r = _assign_with_residual(flat, self.patterns,
                                             self.residual_mode)
            else:
                a, r = _assign_l2(flat, self.patterns), None
            a = a.reshape(blks.shape[0], blks.shape[1])
            self.assignments.append(a)
            kids = self.pattern_kids[a]
            self.assignment_kids.append(kids.copy())
            if r is not None:
                self.residuals.append(r.reshape(blks.shape[0], -1))
            for i in range(a.shape[0]):
                for b in range(a.shape[1]):
                    self.ptable.point(f"L{li}B{i}_{b}", int(kids[i, b]),
                                      authority, reason)

    # -- materialize -----------------------------------------------------
    def effective_trims(self, li: int) -> np.ndarray:
        fan_out, fan_in = self._agg_trims[li].shape
        eff = self.patterns[self.assignments[li]].reshape(fan_out, -1)
        if self.residual_mode:
            eff = eff + self.residuals[li]
        if self.sub_block:
            eff = eff + self.sub_correction(li)
        eff = np.clip(eff, -self.rmax, self.rmax)
        return eff[:, :fan_in].astype(np.int8)

    def weights(self, li: int) -> np.ndarray:
        centers = np.array([self.palette.center(int(k))
                            for k in self.center_idx[li]])
        centers = centers + self.center_offsets[li].astype(np.float64) * self.step
        return centers[:, None] + self.effective_trims(li).astype(np.float64) * self.step

    def biases(self, li: int) -> np.ndarray:
        c = self.palette.center(self.bias_idx[li]) + self.bias_offsets[li] * self.step
        return c + self.bias_trims[li].astype(np.float64) * self.step

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for li in range(len(self.assignments)):
            h = h @ self.weights(li).T + self.biases(li)
            if li < len(self.assignments) - 1:
                h = np.tanh(h)
        return h

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.forward(x) - y) ** 2))

    # -- metadata moves ---------------------------------------------------
    def mint_center(self, value: float, authority: float) -> tuple[int, int]:
        """Mint (or reuse) the derived center entry nearest `value`."""
        k, c = self.palette.nearest(value)
        if k not in self._kid_by_idx:
            self._kid_by_idx[k] = self.table.mint(c, authority=authority,
                                                  origin="derived")
        return k, self._kid_by_idx[k]

    def repoint_block(self, li: int, i: int, b: int, new_idx: int,
                      authority: float, reason: str = "repoint") -> None:
        old_kid = int(self.assignment_kids[li][i, b])
        new_kid = int(self.pattern_kids[new_idx])
        if new_kid != old_kid:
            self.ptable.point(f"L{li}B{i}_{b}", new_kid, authority, reason,
                              from_kid=old_kid)
            self.assignments[li][i, b] = new_idx
            self.assignment_kids[li][i, b] = new_kid

    def repoint_sub_block(self, li: int, i: int, s: int, new_idx: int,
                          authority: float, reason: str = "repoint") -> None:
        old_kid = int(self.sub_assignment_kids[li][i, s])
        new_kid = int(self.subpattern_kids[new_idx])
        if new_kid != old_kid:
            self.sub_table.point(f"L{li}S{i}_{s}", new_kid, authority, reason,
                                 from_kid=old_kid)
            self.sub_assignments[li][i, s] = new_idx
            self.sub_assignment_kids[li][i, s] = new_kid

    def injure_blocks(self, frac: float = 0.3, seed: int = 7):
        rng = np.random.default_rng(seed)
        hurt = []
        for li in range(len(self.assignments)):
            a = self.assignments[li]
            for i in range(a.shape[0]):
                for b in range(a.shape[1]):
                    if rng.random() < frac:
                        old = int(a[i, b])
                        wrong = int(rng.integers(0, len(self.patterns)))
                        if wrong != old:
                            self.repoint_block(li, i, b, wrong, 5.0,
                                               reason="injury")
                            hurt.append((li, i, b, old))
        return hurt

    def restore_blocks(self, hurt, dock: float = 0.6) -> None:
        for li, i, b, old in hurt:
            self.repoint_block(li, i, b, old, 6.0 * dock, reason="restore")

    # -- accounting ---------------------------------------------------------
    def n_connections(self) -> int:
        return int(sum(t.size for t in self._agg_trims)
                   + sum(b.size for b in self.bias_trims))

    def n_blocks(self) -> int:
        return int(sum(a.size for a in self.assignments))

    def live_patterns(self) -> int:
        used = set()
        for a in self.assignments:
            used.update(int(v) for v in np.unique(a))
        return len(used)

    def storage(self) -> dict[str, int]:
        n = self.n_connections()
        dense = n * 4
        scalars = self.palette.scalars_bytes()
        idx_bits = self.palette.index_bits()
        center_pointers = len(pack_indices(
            [int(k) for c in self.center_idx for k in c] + list(self.bias_idx),
            idx_bits))
        n_rows = int(sum(len(c) for c in self.center_idx) + len(self.bias_idx))
        offsets = (n_rows * 3 + 7) // 8
        bias_trims = (int(sum(b.size for b in self.bias_trims)) * 3 + 7) // 8
        live = self.live_patterns()
        ptr_bits = _bits_for(live)
        ptr_stream = pack_indices(
            [int(v) for a in self.assignments for v in a.ravel()], ptr_bits)
        pattern_pointers = len(ptr_stream)
        pattern_table = (live * self.block_size * 3 + 7) // 8
        resid_packed, resid_stream = 0, b""
        if self.residual_mode:
            bits = 1 if self.residual_mode == "bit1" else 2
            vals = []
            for li, r in enumerate(self.residuals):
                fan_in = self._agg_trims[li].shape[1]
                vals.append((r[:, :fan_in].ravel() + (0 if bits == 1 else 1))
                            .astype(np.uint8))
            flat = np.concatenate(vals)
            resid_packed = (len(flat) * bits + 7) // 8
            resid_stream = zlib.compress(flat.tobytes(), 9)
        sub_pointers, sub_table_packed, sub_ptr_bits, live_sub = 0, 0, 0, 0
        sub_stream = b""
        if self.sub_block:
            used_sub = set()
            for a in self.sub_assignments:
                used_sub.update(int(v) for v in np.unique(a))
            live_sub = len(used_sub)
            sub_ptr_bits = _bits_for(live_sub)
            sub_stream = pack_indices(
                [int(v) for a in self.sub_assignments for v in a.ravel()],
                sub_ptr_bits)
            sub_pointers = len(sub_stream)
            sub_table_packed = (live_sub * self.sub_block * 2 + 7) // 8
        packed_total = (scalars + center_pointers + offsets + bias_trims
                        + pattern_pointers + pattern_table + resid_packed
                        + sub_pointers + sub_table_packed)
        stream_total = (scalars + center_pointers + offsets + bias_trims
                        + pattern_table + sub_table_packed
                        + len(zlib.compress(ptr_stream + resid_stream
                                            + sub_stream, 9)))
        crec = self.table.storage_bytes()
        prec = self.ptable.storage_bytes()
        srec = (self.sub_table.storage_bytes() if self.sub_block
                else {"with_record": 0, "ledger": 0})
        return {
            "dense_float32": dense,
            "scalars": scalars,
            "center_pointers": center_pointers,
            "offsets_packed": offsets,
            "bias_trims_packed": bias_trims,
            "pattern_pointers": pattern_pointers,
            "pattern_ptr_bits": ptr_bits,
            "pattern_table_packed": pattern_table,
            "residuals_packed": resid_packed,
            "live_patterns": live,
            "patterns_minted": len(self.ptable.entries),
            "n_blocks": self.n_blocks(),
            "sub_pointers": sub_pointers,
            "sub_ptr_bits": sub_ptr_bits,
            "sub_table_packed": sub_table_packed,
            "live_sub_patterns": live_sub,
            "sub_patterns_minted": (len(self.sub_table.entries)
                                    if self.sub_block else 0),
            "bundle_packed": packed_total,
            "bundle_stream": stream_total,
            "center_record": crec["with_record"],
            "pattern_record": prec["with_record"],
            "sub_pattern_record": srec["with_record"],
            "bundle_with_record": (packed_total + crec["with_record"]
                                   + prec["with_record"] + srec["with_record"]),
            "ledger_bytes": crec["ledger"] + prec["ledger"] + srec["ledger"],
            "bits_per_conn_packed": packed_total * 8.0 / n,
            "bits_per_conn_stream": stream_total * 8.0 / n,
        }
