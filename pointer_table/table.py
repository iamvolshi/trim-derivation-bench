"""The shared weight table.

Darren's formulation (Dec 2, 2026): "the neurons don't actually need any
weights at all, all we need is a table of weights and the neurons point to
what weight in the table they use."

The table is the record. Every entry is born with a KID, carries the weight
value, an authority, and a knowledge-time stamp. Entries are never edited
or deleted. A neuron that changes its mind does not overwrite anything; it
points somewhere else, and the pointing is itself a ledger row.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field


@dataclass
class Entry:
    """One weight in the table, born registered."""

    kid: int
    value: float
    authority: float
    k_born: int  # knowledge-time tick at birth
    origin: str  # why this entry exists: "seed", "mint", "restore"
    uses: int = 0  # how many neurons currently point here


@dataclass
class LedgerRow:
    """One pointing event: a neuron took, left, or returned to an entry."""

    k: int
    neuron: str
    from_kid: int | None
    to_kid: int
    authority: float
    reason: str


class WeightTable:
    """Append-only table of weight entries plus the pointing ledger."""

    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.ledger: list[LedgerRow] = []
        self.k = 0  # knowledge time: ticks on every event
        self._by_value: dict[bytes, int] = {}

    # -- birth ---------------------------------------------------------
    def _tick(self) -> int:
        self.k += 1
        return self.k

    def mint(self, value: float, authority: float = 5.0, origin: str = "mint") -> int:
        """Birth a new entry for `value` (or return the existing KID).

        Exact-value dedup: two neurons needing the same weight share one
        entry. That sharing is where the compression lives.
        """
        key = struct.pack("<f", value)
        if key in self._by_value:
            return self._by_value[key]
        kid = len(self.entries) + 1
        self.entries.append(
            Entry(kid=kid, value=float(value), authority=authority,
                  k_born=self._tick(), origin=origin)
        )
        self._by_value[key] = kid
        return kid

    def seed(self, values: list[float], authority: float = 5.0) -> None:
        for v in values:
            self.mint(v, authority=authority, origin="seed")

    # -- reads ---------------------------------------------------------
    def value(self, kid: int) -> float:
        return self.entries[kid - 1].value

    def entry(self, kid: int) -> Entry:
        return self.entries[kid - 1]

    # -- pointing ------------------------------------------------------
    def point(self, neuron: str, to_kid: int, authority: float,
              reason: str, from_kid: int | None = None) -> LedgerRow:
        row = LedgerRow(k=self._tick(), neuron=neuron, from_kid=from_kid,
                        to_kid=to_kid, authority=authority, reason=reason)
        self.ledger.append(row)
        if from_kid is not None:
            self.entries[from_kid - 1].uses -= 1
        self.entries[to_kid - 1].uses += 1
        return row

    def history(self, neuron: str) -> list[LedgerRow]:
        return [r for r in self.ledger if r.neuron == neuron]

    # -- integrity -----------------------------------------------------
    def seal(self) -> str:
        """Hash of entries + ledger; any silent edit breaks it."""
        h = hashlib.sha256()
        for e in self.entries:
            h.update(struct.pack("<qddq", e.kid, e.value, e.authority, e.k_born))
        for r in self.ledger:
            h.update(f"{r.k}|{r.neuron}|{r.from_kid}|{r.to_kid}|{r.authority}|{r.reason}".encode())
        return h.hexdigest()

    # -- storage accounting --------------------------------------------
    def storage_bytes(self) -> dict[str, int]:
        """Honest byte counts: values alone, and values plus the record."""
        values = len(self.entries) * 8  # one float64 per entry
        # record overhead per entry: kid(8) + authority(8) + k_born(8)
        record = len(self.entries) * (8 + 24)
        ledger = len(self.ledger) * 40  # k, neuron ref, from, to, authority, reason ref
        return {"values": values, "with_record": record, "ledger": ledger}
