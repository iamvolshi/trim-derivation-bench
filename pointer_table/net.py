"""A network whose connections are pointers, not weights.

Every connection holds a KID into the shared WeightTable. The forward pass
reads the table. Learning moves pointers. Nothing in the network stores a
float weight of its own.
"""

from __future__ import annotations

import numpy as np

from .table import WeightTable

GRID = 0.01  # granularity width: values snap to this grid and share entries


def _snap(v: float) -> float:
    return round(round(v / GRID) * GRID, 10)


def snap(v: float) -> float:
    return _snap(v)


class PointerNet:
    """MLP with pointer connections. Layers: list of widths, e.g. [1, 64, 64, 1]."""

    def __init__(self, widths: list[int], table: WeightTable, seed: int = 11) -> None:
        self.widths = widths
        self.table = table
        rng = np.random.default_rng(seed)
        self.pointers: list[np.ndarray] = []  # per layer, int KID matrix
        self.bias_kids: list[np.ndarray] = []
        for li in range(len(widths) - 1):
            fan_in, fan_out = widths[li], widths[li + 1]
            scale = np.sqrt(2.0 / fan_in)
            init = rng.normal(0.0, scale, size=(fan_out, fan_in))
            mat = np.zeros((fan_out, fan_in), dtype=np.int64)
            for i in range(fan_out):
                for j in range(fan_in):
                    # seeds snap to the granularity grid too: the table
                    # holds grid values only, so sharing starts at birth
                    kid = table.mint(_snap(float(init[i, j])), authority=5.0, origin="seed")
                    mat[i, j] = kid
                    table.point(self._name(li, i, j), kid, 5.0, "birth")
            self.pointers.append(mat)
            bmat = np.zeros(fan_out, dtype=np.int64)
            for i in range(fan_out):
                kid = table.mint(0.0, authority=5.0, origin="seed")
                bmat[i] = kid
                table.point(self._bname(li, i), kid, 5.0, "birth")
            self.bias_kids.append(bmat)

    @staticmethod
    def _name(li: int, i: int, j: int) -> str:
        return f"L{li}W{i},{j}"

    @staticmethod
    def _bname(li: int, i: int) -> str:
        return f"L{li}B{i}"

    # -- materialize weights from the table ----------------------------
    def weights(self, li: int) -> np.ndarray:
        vals = np.array([e.value for e in self.table.entries])
        return vals[self.pointers[li] - 1]

    def biases(self, li: int) -> np.ndarray:
        vals = np.array([e.value for e in self.table.entries])
        return vals[self.bias_kids[li] - 1]

    # -- forward -------------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for li in range(len(self.pointers)):
            h = h @ self.weights(li).T + self.biases(li)
            if li < len(self.pointers) - 1:
                h = np.tanh(h)
        return h

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.forward(x) - y) ** 2))

    # -- pointer moves -------------------------------------------------
    def repoint(self, li: int, i: int, j: int, kid: int,
                authority: float, reason: str) -> None:
        old = int(self.pointers[li][i, j])
        self.pointers[li][i, j] = kid
        self.table.point(self._name(li, i, j), kid, authority, reason, from_kid=old)

    def repoint_bias(self, li: int, i: int, kid: int,
                     authority: float, reason: str) -> None:
        old = int(self.bias_kids[li][i])
        self.bias_kids[li][i] = kid
        self.table.point(self._bname(li, i), kid, authority, reason, from_kid=old)

    # -- accounting ----------------------------------------------------
    def recount_uses(self) -> None:
        for e in self.table.entries:
            e.uses = 0
        for p in self.pointers:
            for kid in p.ravel():
                self.table.entries[int(kid) - 1].uses += 1
        for b in self.bias_kids:
            for kid in b.ravel():
                self.table.entries[int(kid) - 1].uses += 1

    def n_connections(self) -> int:
        return int(sum(p.size for p in self.pointers) + sum(b.size for b in self.bias_kids))

    def pointer_bytes(self) -> int:
        """Bytes for all pointers after compaction: live entries relabel
        to dense IDs, so pointer width follows the live table size."""
        live = sum(1 for e in self.table.entries if e.uses > 0)
        per = 1 if live <= 255 else (2 if live <= 65535 else 4)
        return self.n_connections() * per

    def pointer_bits(self) -> int:
        live = max(1, sum(1 for e in self.table.entries if e.uses > 0))
        return int(np.ceil(np.log2(live))) if live > 1 else 1

    def dense_bytes(self) -> int:
        return self.n_connections() * 4  # float32 per weight

    def storage(self) -> dict[str, int]:
        self.recount_uses()
        t = self.table.storage_bytes()
        live = sum(1 for e in self.table.entries if e.uses > 0)
        return {
            "dense_float32": self.dense_bytes(),
            "pointers": self.pointer_bytes(),
            "live_entries": live,
            "table_values": t["values"],
            "live_table_values": live * 8,
            "table_with_record": t["with_record"],
            "ledger": t["ledger"],
            "pointer_total": self.pointer_bytes() + live * 8,
            "pointer_total_with_record": self.pointer_bytes() + t["with_record"] + t["ledger"],
        }
