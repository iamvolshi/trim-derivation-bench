"""Strengthened bench run: held-out scoring, blind repair, tiny-net row.

Answers the Dec 3, 2026 review criticisms on the headline row
(widths [1, 1024, 1024, 1], block 64, 32 patterns):

1. Held-out scoring: 1,024 fresh points (seed 103) the nets never
   trained on. Dense, aggregate, and trim-derivation rows report
   training loss and held-out loss side by side.
2. Blind repair: the standing state is sealed to an external
   anchor, live memory is corrupted silently (block pointers,
   pattern values, pattern map, center pointers, bias trims),
   and repair must detect and restore from the record alone.
3. Tiny-net baseline: the critics' 97-parameter net ([1, 8, 8, 1])
   trained under the bench protocol and 20x past it, injured the
   same way, with its recovery measured in retraining steps.

Writes strengthen-results.json. Exit code 0 when every check
passes: held-out parity, blind detection complete, repair exact,
tiny row measured.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from pointer_table.bench import data
from pointer_table.bench_trim_derivation import _load_stage1
from pointer_table.blind_repair import run_blind_repair
from pointer_table.heldout import (dense_loss, held_out_data, score_row,
                                    train_dense_weights)
from pointer_table.tiny_baseline import run_tiny_baseline
from pointer_table.train_trim_derivation import (build_from_snapshot,
                                                 finetune, train_stage1)

RESULTS = Path(__file__).resolve().parent / "strengthen-results.json"


def main() -> int:
    widths = [1, 1024, 1024, 1]
    x, y = data()
    xh, yh = held_out_data()
    t0 = time.perf_counter()
    out: dict = {"widths": widths, "setting": "block 64, 32 patterns"}

    cache = Path(__file__).resolve().parent / "stage1-cache-1024"
    if "--from-scratch" not in sys.argv and cache.with_suffix(".npz").exists():
        print("stage 1: load shipped aggregate cache...", flush=True)
        agg = _load_stage1(cache)
    else:
        print("stage 1: train aggregate (1000 steps)...", flush=True)
        agg = train_stage1(widths, x, y, steps=1000, lr=0.02)

    print("stage 2-3: cluster, assign, fine-tune (1000 steps)...", flush=True)
    net = build_from_snapshot(agg, 64, 32)
    losses = finetune(net, x, y, steps=1000, lr=0.02)
    st = net.storage()

    # Dense at lr 0.02 diverges at this width (train loss 35.0);
    # lr chosen by a 300-step train-loss probe over
    # {0.02, 0.005, 0.002, 0.001}: 0.001 won (0.19885 at 300 steps).
    print("dense baseline at 1024 (1000 steps, lr 0.001)...", flush=True)
    dw, db, _ = train_dense_weights(widths, x, y, steps=1000, lr=0.001)

    # ---- 1. held-out scoring -------------------------------------
    rows = {
        "dense": score_row(lambda a, b: dense_loss(dw, db, a, b), x, y, xh, yh),
        "aggregate": score_row(agg.loss, x, y, xh, yh),
        "trim_derivation": score_row(net.loss, x, y, xh, yh),
    }
    held_parity = (rows["trim_derivation"]["heldout_loss"]
                   <= rows["aggregate"]["heldout_loss"] + 0.01)
    held_vs_dense = (rows["trim_derivation"]["heldout_loss"]
                     - rows["dense"]["heldout_loss"])
    out["heldout"] = {
        "heldout_points": int(xh.shape[0]),
        "heldout_seed": 103,
        "rows": rows,
        "trim_vs_aggregate_heldout_parity": bool(held_parity),
        "trim_minus_dense_heldout": held_vs_dense,
        "bundle_packed": st["bundle_packed"],
        "dense_float32": st["dense_float32"],
        "gain_packed_pct": 100.0 * (1.0 - st["bundle_packed"]
                                    / st["dense_float32"]),
    }
    print(f"  dense    train {rows['dense']['train_loss']:.5f}  "
          f"held-out {rows['dense']['heldout_loss']:.5f}")
    print(f"  aggregate train {rows['aggregate']['train_loss']:.5f}  "
          f"held-out {rows['aggregate']['heldout_loss']:.5f}")
    print(f"  trim-deriv train {rows['trim_derivation']['train_loss']:.5f}  "
          f"held-out {rows['trim_derivation']['heldout_loss']:.5f}  "
          f"(held-out parity vs aggregate: {held_parity})")

    # ---- 2. blind repair ------------------------------------------
    print("blind repair: seal, corrupt silently, detect, restore...",
          flush=True)
    blind = run_blind_repair(net, x, y, corrupt_kwargs={"frac": 0.3})
    out["blind_repair"] = blind
    print(f"  corrupted {blind['total_corrupted']} sites across 5 classes; "
          f"detected {blind['total_detected']} "
          f"({blind['detection_rate'] * 100:.1f}%), "
          f"clean false positives {blind['clean_false_positives']}")
    print(f"  loss {blind['loss_before']:.5f} -> corrupted "
          f"{blind['loss_corrupted']:.5f} -> restored "
          f"{blind['loss_restored']:.5f} (exact: {blind['exact']}); "
          f"verify {blind['verify_ms']:.1f} ms, "
          f"repair {blind['repair_ms']:.1f} ms, 0 gradient steps")

    # ---- 3. tiny-net baseline --------------------------------------
    print("tiny-net baseline (97 params)...", flush=True)
    tiny = run_tiny_baseline(x, y, xh, yh)
    out["tiny_baseline"] = tiny
    print(f"  97 params, {tiny['storage_bytes_float32']} bytes fp32; "
          f"1000 steps: train {tiny['protocol_1000']['train_loss']:.5f} "
          f"held-out {tiny['protocol_1000']['heldout_loss']:.5f}; "
          f"20000 steps: train {tiny['best_20000']['train_loss']:.5f} "
          f"held-out {tiny['best_20000']['heldout_loss']:.5f}")
    inj = tiny["injury"]
    print(f"  injury: {inj['weights_zeroed']} weights zeroed, loss "
          f"{inj['loss_before']:.5f} -> {inj['loss_injured']:.5f}; "
          f"recovery = retraining, {inj['retrain_steps']} steps "
          f"({inj['retrain_seconds']:.1f}s), recovered: {inj['recovered']}")

    out["seconds"] = time.perf_counter() - t0
    RESULTS.write_text(json.dumps(out, indent=2))

    checks = {
        "held-out parity (trim <= aggregate + 0.01)": held_parity,
        "blind detection complete": blind["detection_rate"] == 1.0,
        "blind repair exact": blind["exact"],
        "no false positives on clean net":
            blind["clean_false_positives"] == 0,
        "post-repair verify clean": blind["post_repair_findings"] == 0,
        "tiny row measured (97 params)": tiny["params"] == 97,
    }
    print()
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_ok = all(checks.values())
    print()
    print("RESULT:", "PASS - strengthened bench holds"
          if all_ok else "FAIL - see checks above")
    print(f"wrote {RESULTS.name} in {out['seconds']:.0f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
