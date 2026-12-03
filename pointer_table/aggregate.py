"""The stacked aggregate: derivation + pointer table + trim + hybrid.

Darren's file-system framing (Dec 2, 2026): file systems use metadata
to point at data. When they move something, they never move the data,
they just change the pointers. The aggregate is built exactly that
way, in two layers:

- DATA layer: derived centers. A few scalars generate the palette;
  each center a row uses is minted once into the record as a KID'd
  entry (authority, k-time, origin "derived"). Entries are never
  edited, never moved, never deleted.
- METADATA layer: per row, a pointer (palette index + KID) plus a
  3-bit row offset, and per connection a 3-bit trim. The row offset
  is the recursion Darren named: the center itself gets a trim, so
  the effective row center lands on any grid value while the stored
  center stays derived. Learning, center moves, injury, and restore
  change pointers, offsets, and trims only. The data stays put;
  every pointer change is a ledger row.

Weight = derived center(pointer) + row offset * step + trim * step.
Transfer form: scalars + packed center pointers + hybrid-encoded
trim stream. The record form adds the KID'd entries and ledger, and
both sizes are reported.
"""

from __future__ import annotations

import zlib

import numpy as np

from .derivation import DerivedPalette
from .hybrid import encode_indices_text, encode_trims, pack_indices
from .table import WeightTable


class AggregateNet:
    """MLP: rows point at derived centers, connections hold 3-bit trims."""

    def __init__(self, widths: list[int], table: WeightTable, seed: int = 11,
                 palette: DerivedPalette | None = None) -> None:
        self.widths = widths
        self.table = table
        self.palette = palette or DerivedPalette()
        self.rmax = self.palette.rmax
        self.step = self.palette.grid_step
        rng = np.random.default_rng(seed)
        self.center_idx: list[np.ndarray] = []   # metadata: palette index per row
        self.center_kids: list[np.ndarray] = []  # metadata: KID per row
        self.center_offsets: list[np.ndarray] = []  # metadata: row trim of the center
        self.trims: list[np.ndarray] = []        # per connection, -3..+3
        self.bias_idx: list[int] = []
        self.bias_kids: list[int] = []
        self.bias_offsets: list[int] = []
        self.bias_trims: list[np.ndarray] = []
        self._kid_by_idx: dict[int, int] = {}
        for li in range(len(widths) - 1):
            fan_in, fan_out = widths[li], widths[li + 1]
            scale = np.sqrt(2.0 / fan_in)
            init = rng.normal(0.0, scale, size=(fan_out, fan_in))
            idx = np.zeros(fan_out, dtype=np.int64)
            kids = np.zeros(fan_out, dtype=np.int64)
            offsets = np.zeros(fan_out, dtype=np.int8)
            trims = np.zeros((fan_out, fan_in), dtype=np.int8)
            for i in range(fan_out):
                k, kid = self._point_row(li, i, float(np.median(init[i])),
                                         authority=5.0, reason="birth")
                idx[i], kids[i] = k, kid
                offsets[i] = self.palette.decompose(
                    float(np.median(init[i])))[1]
                c = self.palette.center(k) + int(offsets[i]) * self.step
                trims[i] = np.clip(np.round((init[i] - c) / self.step),
                                   -self.rmax, self.rmax).astype(np.int8)
            self.center_idx.append(idx)
            self.center_kids.append(kids)
            self.center_offsets.append(offsets)
            self.trims.append(trims)
            k0, kid0 = self._mint_center(0.0, authority=5.0)
            self.table.point(f"L{li}BC", kid0, 5.0, "birth")
            self.bias_idx.append(k0)
            self.bias_kids.append(kid0)
            self.bias_offsets.append(0)
            self.bias_trims.append(np.zeros(fan_out, dtype=np.int8))

    # -- metadata moves: pointers change, data never does --------------
    def _mint_center(self, value: float, authority: float) -> tuple[int, int]:
        k, c = self.palette.nearest(value)
        if k not in self._kid_by_idx:
            self._kid_by_idx[k] = self.table.mint(c, authority=authority,
                                                  origin="derived")
        return k, self._kid_by_idx[k]

    def _point_row(self, li: int, i: int, target_center: float,
                   authority: float, reason: str,
                   from_kid: int | None = None) -> tuple[int, int]:
        k, kid = self._mint_center(target_center, authority)
        self.table.point(f"L{li}C{i}", kid, authority, reason, from_kid=from_kid)
        return k, kid

    def move_row(self, li: int, i: int, target_center: float,
                 authority: float, reason: str = "center-move") -> None:
        """Move a row: change its pointer. The center data stays put."""
        old_kid = int(self.center_kids[li][i])
        k, kid = self._mint_center(target_center, authority)
        if kid != old_kid:
            self.table.point(f"L{li}C{i}", kid, authority, reason,
                             from_kid=old_kid)
            self.center_idx[li][i] = k
            self.center_kids[li][i] = kid

    def set_row(self, li: int, i: int, target_row: np.ndarray,
                authority: float, record: bool) -> None:
        med = float(np.median(target_row))
        k, offset = self.palette.decompose(med)
        if record:
            self.move_row(li, i, med, authority)
        else:
            kid = self._mint_center(med, authority)[1]
            self.center_idx[li][i] = k
            self.center_kids[li][i] = kid
        self.center_offsets[li][i] = offset
        c = self.palette.center(k) + offset * self.step
        self.trims[li][i] = np.clip(np.round((target_row - c) / self.step),
                                    -self.rmax, self.rmax).astype(np.int8)

    # -- materialize ---------------------------------------------------
    def weights(self, li: int) -> np.ndarray:
        centers = np.array([self.palette.center(int(k))
                            for k in self.center_idx[li]])
        centers = centers + self.center_offsets[li].astype(np.float64) * self.step
        return centers[:, None] + self.trims[li].astype(np.float64) * self.step

    def biases(self, li: int) -> np.ndarray:
        c = self.palette.center(self.bias_idx[li]) + self.bias_offsets[li] * self.step
        return c + self.bias_trims[li].astype(np.float64) * self.step

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for li in range(len(self.trims)):
            h = h @ self.weights(li).T + self.biases(li)
            if li < len(self.trims) - 1:
                h = np.tanh(h)
        return h

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.forward(x) - y) ** 2))

    # -- injury / restore: pointer moves only --------------------------
    def injure_rows(self, frac: float = 0.3, seed: int = 7):
        rng = np.random.default_rng(seed)
        hurt = []
        for li in range(len(self.center_idx)):
            for i in range(len(self.center_idx[li])):
                if rng.random() < frac:
                    old_k = int(self.center_idx[li][i])
                    wrong = int(rng.integers(0, self.palette.size))
                    if wrong != old_k:
                        self.move_row(li, i, self.palette.center(wrong),
                                      5.0, reason="injury")
                        hurt.append((li, i, old_k))
        return hurt

    def restore_rows(self, hurt, dock: float = 0.6) -> None:
        for li, i, old_k in hurt:
            self.move_row(li, i, self.palette.center(old_k),
                          6.0 * dock, reason="restore")

    # -- accounting ----------------------------------------------------
    def n_connections(self) -> int:
        return int(sum(t.size for t in self.trims)
                   + sum(b.size for b in self.bias_trims))

    def n_rows(self) -> int:
        return int(sum(len(c) for c in self.center_idx) + len(self.bias_idx))

    def _all_trims(self) -> np.ndarray:
        parts = [t.ravel() for t in self.trims] + [b.ravel() for b in self.bias_trims]
        return np.concatenate(parts)

    def _all_indices(self) -> list[int]:
        out: list[int] = []
        for c in self.center_idx:
            out.extend(int(k) for k in c)
        out.extend(self.bias_idx)
        return out

    def storage(self) -> dict[str, int]:
        n = self.n_connections()
        dense = n * 4
        scalars = self.palette.scalars_bytes()
        idx_bits = self.palette.index_bits()
        pointers = len(pack_indices(self._all_indices(), idx_bits))
        offsets = (self.n_rows() * 3 + 7) // 8  # 3-bit row offset per row
        trims = self._all_trims()
        packed = (n * 3 + 7) // 8
        hybrid = len(encode_trims(trims, self.rmax))
        stream = len(zlib.compress((trims.astype(np.int16) + self.rmax)
                                   .astype(np.uint8).tobytes(), 9))
        live = len({int(k) for c in self.center_kids for k in c}
                   | set(self.bias_kids))
        rec = self.table.storage_bytes()
        return {
            "dense_float32": dense,
            "scalars": scalars,
            "pointers_packed": pointers,
            "offsets_packed": offsets,
            "pointers_text": len(encode_indices_text(self._all_indices())),
            "trims_packed": packed,
            "trims_hybrid": hybrid,
            "trims_stream": stream,
            "live_centers": live,
            "palette_size": self.palette.size,
            "aggregate_packed": scalars + pointers + offsets + packed,
            "aggregate_hybrid": scalars + pointers + offsets + hybrid,
            "aggregate_stream": scalars + pointers + offsets + stream,
            "record_entries": rec["with_record"],
            "ledger": rec["ledger"],
            "aggregate_with_record": scalars + pointers + offsets + packed + rec["with_record"],
        }
