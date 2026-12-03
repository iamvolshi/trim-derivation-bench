"""Derivation: few scalars generate the centers.

Darren's Dec 1 ladder (Mode B) proved the principle at scale: weights
derived from the record, nothing stored dense, entries growing at a
fractional power of model size. The aggregate applies the same move to
the trim centers. Instead of storing a free float per row center, a
small scalar set generates the whole center palette:

    center(k) = origin + k * coarse_step

with coarse_step = (2 * RMAX + 1) * grid_step, so every grid value is
exactly one derived center plus one trim in -RMAX..+RMAX. The palette
is generated, never stored. A center enters the record (as a KID'd
table entry, origin "derived") only when a row first points at it.

Storage cost of derivation: the scalars themselves, counted honestly
in the aggregate accounting. The rule is code, like the int8
dequantization code counted in the ladder bundles.
"""

from __future__ import annotations

import struct

GRID_STEP = 0.01
RMAX = 3  # trims -3..+3, 3 bits per connection


class DerivedPalette:
    """Centers generated from scalars: origin + k * coarse_step."""

    def __init__(self, origin: float = -8.0, grid_step: float = GRID_STEP,
                 rmax: int = RMAX, span: float = 16.0) -> None:
        self.origin = float(origin)
        self.grid_step = float(grid_step)
        self.rmax = int(rmax)
        self.coarse_step = (2 * self.rmax + 1) * self.grid_step
        self.size = int(round(span / self.coarse_step)) + 1

    # -- generation ----------------------------------------------------
    def center(self, k: int) -> float:
        """The k-th derived center. Generated, not stored."""
        return round(self.origin + k * self.coarse_step, 10)

    def nearest(self, value: float) -> tuple[int, float]:
        """Palette index and center closest to `value` (clamped)."""
        k = int(round((value - self.origin) / self.coarse_step))
        k = max(0, min(self.size - 1, k))
        return k, self.center(k)

    def decompose(self, value: float) -> tuple[int, int]:
        """Split a grid value into (palette index, trim).

        Exact for any value on the grid inside the palette span:
        value == center(k) + trim * grid_step, trim in -rmax..+rmax.
        """
        k, c = self.nearest(value)
        trim = int(round((value - c) / self.grid_step))
        trim = max(-self.rmax, min(self.rmax, trim))
        return k, trim

    # -- accounting ----------------------------------------------------
    def scalars(self) -> tuple[float, float, float]:
        return (self.origin, self.grid_step, self.coarse_step)

    def scalars_bytes(self) -> int:
        return len(struct.pack("<ddd", *self.scalars()))

    def index_bits(self) -> int:
        bits = 0
        while (1 << bits) < self.size:
            bits += 1
        return bits
