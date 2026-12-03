"""Bench: pointer table vs dense floats, across sizes.

Task: learn y = sin(2x) + 0.5*sin(5x) on x in [-pi, pi]. Same steps and
learning rate for both. Reports loss, entries vs connections, and storage
in bytes with gains in percent.
"""

from __future__ import annotations

import numpy as np

from .net import PointerNet
from .table import WeightTable
from .train import injure, restore, train_dense, train_pointer


def data(n: int = 256, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, size=(n, 1))
    y = np.sin(2 * x) + 0.5 * np.sin(5 * x)
    return x, y


def run(widths, steps: int = 1000, lr: float = 0.02) -> dict:
    x, y = data()
    table = WeightTable()
    net = PointerNet(widths, table, seed=11)
    losses = train_pointer(net, x, y, steps=steps, lr=lr)
    dense_losses = train_dense(widths, x, y, steps=steps, lr=lr, seed=11)
    st = net.storage()
    gain = 100.0 * (1.0 - st["pointer_total"] / st["dense_float32"])
    gain_rec = 100.0 * (1.0 - st["pointer_total_with_record"] / st["dense_float32"])
    return {
        "widths": widths,
        "connections": net.n_connections(),
        "entries": len(table.entries),
        "ledger_rows": len(table.ledger),
        "pointer_loss": losses[-1],
        "dense_loss": dense_losses[-1],
        "storage": st,
        "gain_pct": gain,
        "gain_with_record_pct": gain_rec,
        "net": net,
        "x": x,
        "y": y,
    }


def main() -> None:
    print("POINTER TABLE BENCH — neurons hold pointers, the table holds weights")
    print("task: y = sin(2x) + 0.5 sin(5x), 1000 steps, lr 0.02, grid 0.01, consolidate every 50")
    print()
    results = {}
    for widths in ([1, 16, 16, 1], [1, 64, 64, 1], [1, 256, 256, 1]):
        r = run(widths)
        results[tuple(widths)] = r
        st = r["storage"]
        print(f"net {widths}: connections {r['connections']:,}, table entries {r['entries']:,} "
              f"({st['live_entries']:,} live), ledger rows {r['ledger_rows']:,}")
        print(f"  loss: pointer {r['pointer_loss']:.5f} vs dense {r['dense_loss']:.5f}")
        print(f"  storage: dense {st['dense_float32']:,} B | pointers {st['pointers']:,} B + "
              f"live table {st['live_table_values']:,} B = {st['pointer_total']:,} B "
              f"({r['gain_pct']:.1f}% smaller)")
        print(f"  with the record kept: {st['pointer_total_with_record']:,} B "
              f"({r['gain_with_record_pct']:.1f}% smaller)")
        print()
    # injury / restore on the middle net
    r = results[(1, 64, 64, 1)]
    net, x, y = r["net"], r["x"], r["y"]
    before = net.loss(x, y)
    hurt = injure(net, frac=0.3)
    injured = net.loss(x, y)
    restore(net, hurt)
    restored = net.loss(x, y)
    print("INJURY / RESTORE (64-wide net):")
    print(f"  trained loss {before:.5f} -> injured {injured:.5f} -> restored {restored:.5f}")
    print(f"  connections injured: {len(hurt)}; every move is a ledger row; "
          f"restored authority docked to 60% (the scar stays)")
    print(f"  table seal: {net.table.seal()[:16]}...")


if __name__ == "__main__":
    main()
