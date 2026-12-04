"""Reproduce the trim-derivation 1024 row: 99.64% smaller, repair exact.

One setting, run clean from scratch:
  widths [1, 1024, 1024, 1] (1,052,673 connections)
  variant A (pure patterns), block 64, 32 patterns
  stage 1: train the aggregate 1,000 steps, lr 0.02 (seed 11)
  stage 2: cluster trim blocks into 32 patterns, assign (seed 5)
  stage 3: fine-tune 1,000 steps under the codebook, lr 0.02
  repair: injure 30% of block pattern pointers, restore by repointing

Expected (recorded Dec 3, 2026, trimderiv-results.jsonl):
  loss 0.21478 vs aggregate 0.26282 (parity, ahead)
  bundle_packed 15,273 bytes vs dense float32 4,210,692 = 99.64% smaller
  0.116 bits per connection
  repair exact (restored loss == before, digit for digit);
  repair time is machine-dependent (19.7 ms on the recording machine)

Usage: python3 reproduce_1024.py [--from-scratch]
Exit code 0 when every check passes.

Stage 1 (training the aggregate) is the slow part from scratch.
The repo ships its output (stage1-cache-1024.npz/.json, produced
by this same seeded code) so the default run starts at stage 2
and finishes in minutes. Stages 2-3 and the repair, where the
claim lives, always run live. --from-scratch retrains stage 1
too and lands on the same numbers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from pointer_table.bench import data
from pointer_table.bench_trim_derivation import _load_stage1
from pointer_table.heldout import (dense_loss, held_out_data,
                                    train_dense_weights)
from pointer_table.roundtrip import deserialize, payload_bytes, serialize
from pointer_table.train_trim_derivation import (
    build_from_snapshot,
    finetune,
    train_stage1,
)

EXPECTED = {
    "connections": 1_052_673,
    "bundle_packed": 15_273,
    "dense_float32": 4_210_692,
    "gain_packed_pct": 99.64,
    "loss": 0.21478,
    "agg_loss": 0.26282,
}


def main() -> int:
    widths = [1, 1024, 1024, 1]
    x, y = data()
    t0 = time.perf_counter()

    cache = Path(__file__).resolve().parent / "stage1-cache-1024"
    if "--from-scratch" not in sys.argv and cache.with_suffix(".npz").exists():
        print("stage 1: load shipped aggregate cache "
              "(--from-scratch retrains it)...", flush=True)
        agg = _load_stage1(cache)
    else:
        print("stage 1: train aggregate (1000 steps)...", flush=True)
        agg = train_stage1(widths, x, y, steps=1000, lr=0.02)
    agg_loss = agg.loss(x, y)
    print(f"  aggregate loss {agg_loss:.5f}", flush=True)

    print("stage 2: cluster + assign (block 64, 32 patterns)...", flush=True)
    net = build_from_snapshot(agg, 64, 32)
    print(f"  post-assign loss {net.loss(x, y):.5f}", flush=True)

    print("stage 3: fine-tune under codebook (1000 steps)...", flush=True)
    losses = finetune(net, x, y, steps=1000, lr=0.02)
    loss = losses[-1]
    st = net.storage()
    gain = 100.0 * (1.0 - st["bundle_packed"] / st["dense_float32"])

    print("held-out scoring: dense baseline + 1,024 fresh points "
          "(seed 103, never trained on)...", flush=True)
    xh, yh = held_out_data()
    # dense lr 0.02 diverges at this width; 0.001 won a 300-step
    # train-loss probe over {0.02, 0.005, 0.002, 0.001}
    dw, db, _ = train_dense_weights(widths, x, y, steps=1000, lr=0.001)
    dense_train = dense_loss(dw, db, x, y)
    dense_held = dense_loss(dw, db, xh, yh)
    agg_held = agg.loss(xh, yh)
    trim_held = net.loss(xh, yh)
    held_parity = trim_held <= agg_held + 0.01

    print("repair: injure 30% of block pointers, restore...", flush=True)
    before = net.loss(x, y)
    hurt = net.injure_blocks(frac=0.3)
    injured = net.loss(x, y)
    t1 = time.perf_counter()
    net.restore_blocks(hurt)
    repair_ms = (time.perf_counter() - t1) * 1000.0
    restored = net.loss(x, y)
    exact = abs(restored - before) < 1e-12

    print("round-trip: write the bundle to a file, reload, "
          "re-measure...", flush=True)
    blob = serialize(net)
    bundle_file = Path(__file__).resolve().parent / "bundle-1024.tdv"
    bundle_file.write_bytes(blob)
    file_bytes = bundle_file.stat().st_size
    reloaded = deserialize(bundle_file.read_bytes())
    reloaded_loss = reloaded.loss(x, y)
    payload = payload_bytes(net)
    roundtrip_exact = abs(reloaded_loss - before) < 1e-12
    payload_matches = payload == st["bundle_packed"]

    print()
    print("=" * 62)
    print("TRIM DERIVATION 1024 / block 64 / 32 patterns")
    print("=" * 62)
    print(f"connections        {net.n_connections():,}")
    print(f"dense loss         train {dense_train:.5f}  "
          f"held-out {dense_held:.5f}")
    print(f"aggregate loss     train {agg_loss:.5f}  "
          f"held-out {agg_held:.5f}")
    print(f"trim-deriv loss    train {loss:.5f}  held-out {trim_held:.5f}  "
          f"(train parity: {loss <= agg_loss + 0.01}, "
          f"held-out parity: {held_parity})")
    print(f"dense float32      {st['dense_float32']:,} bytes")
    print(f"bundle packed      {st['bundle_packed']:,} bytes")
    print(f"bundle with record {st['bundle_with_record']:,} bytes")
    print(f"gain packed        {gain:.2f}% smaller")
    print(f"bits/connection    {st['bits_per_conn_packed']:.3f}")
    print(f"live patterns      {st['live_patterns']} of {st['patterns_minted']} minted")
    print(f"repair             {len(hurt):,} blocks moved, {repair_ms:.1f} ms")
    print(f"repair exact       {exact}  (before {before:.5f}, "
          f"injured {injured:.5f}, restored {restored:.5f})")
    print(f"bundle file        {file_bytes:,} bytes on disk "
          f"(payload {payload:,} + header {file_bytes - payload})")
    print(f"reloaded loss      {reloaded_loss:.5f}  "
          f"(round-trip exact: {roundtrip_exact})")
    print(f"total time         {time.perf_counter() - t0:.0f}s")
    print()

    checks = {
        "connections == 1,052,673": net.n_connections() == EXPECTED["connections"],
        "bundle_packed == 15,273": st["bundle_packed"] == EXPECTED["bundle_packed"],
        "gain >= 99.6%": gain >= 99.6,
        "loss within 0.005 of 0.21478": abs(loss - EXPECTED["loss"]) < 0.005,
        "parity (loss <= agg + 0.01)": loss <= agg_loss + 0.01,
        "held-out parity (held <= agg held + 0.01)": held_parity,
        "repair exact": exact,
        "round-trip payload == bundle_packed": payload_matches,
        "reloaded loss == original loss": roundtrip_exact,
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_ok = all(checks.values())
    print()
    print("RESULT:", "PASS - 99.64% reproduced" if all_ok else "FAIL - see checks above")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
