"""Bench: trim derivation vs the aggregate's 90.6% ceiling.

Darren's question (Dec 3, 2026): "90% is perfectly good... Can we
get it to 99? I don't care about 99.9. Just if we can get it to 99%
that's a good enough number." And his priority: "The biggest thing
for me isn't the compression. It's the Restore speed." So this
bench measures both: the parity frontier in bits per connection
(99% smaller = 0.32 bits/conn), and repair time at every setting.

Variants:
  A  pure patterns: block trim = pattern pointer
  B  pattern + residual: 1-bit {0,+1} or ternary {-1,0,+1}
  C  two-level: block pattern + sub-block pattern corrections

Protocol mirrors bench_aggregate: same task, seed, lr. Stage 1
trains the aggregate 1,000 steps (baselines read from the Dec 2
agg-results.jsonl and re-verified), stage 2 clusters + assigns,
stage 3 fine-tunes 1,000 steps under the codebook. At 1024, a
setting that misses parity gets 1,500 more steps (the Dec 2
convergence protocol). Results append to trimderiv-results.jsonl
per setting; the sweep skips settings already recorded.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .bench import data
from .train_trim_derivation import build_from_snapshot, finetune, train_stage1

RESULTS = Path(__file__).resolve().parents[1] / "trimderiv-results.jsonl"
BASELINES = Path(__file__).resolve().parents[1] / "agg-results.jsonl"
WIDTHS = ([1, 16, 16, 1], [1, 64, 64, 1], [1, 256, 256, 1],
          [1, 512, 512, 1], [1, 1024, 1024, 1])

SETTINGS: list[dict] = []
for _b in (8, 16, 32, 64):
    for _p in (32, 64, 128, 256):
        SETTINGS.append({"variant": "A", "block": _b, "patterns": _p})
for _b, _p in ((16, 64), (16, 128), (32, 128), (32, 256), (64, 256)):
    for _r in ("bit1", "ternary"):
        SETTINGS.append({"variant": "B", "block": _b, "patterns": _p,
                         "residual": _r})
for _b, _p, _sp in ((64, 32, 8), (64, 32, 16), (64, 64, 16),
                    (64, 128, 16), (32, 32, 8), (32, 64, 16)):
    SETTINGS.append({"variant": "C", "block": _b, "patterns": _p,
                     "sub_block": 16, "sub_patterns": _sp})


def settings_for_width(w: int) -> list[dict]:
    """Full grid at 16/64/256. At 512/1024 the residual variant
    cannot reach 99% by arithmetic (1-2 residual bits/conn floor),
    so it runs a representative subset; A and C run full."""
    if w < 512:
        return SETTINGS
    keep_b = {(32, 128, "bit1"), (32, 128, "ternary"), (64, 256, "bit1")}
    out = [s for s in SETTINGS
           if s["variant"] != "B"
           or (s["block"], s["patterns"], s["residual"]) in keep_b]
    if w >= 1024:
        # B8 cannot reach 99% (0.625 pointer bits/conn floor) and
        # B16 P128/P256 are dominated by B32 settings at lower bits;
        # the 1024 grid keeps the frontier-relevant settings.
        out = [s for s in out
               if not (s["variant"] == "A" and s["block"] == 8)
               and not (s["variant"] == "A" and s["block"] == 16
                        and s["patterns"] > 64)]
    return out


def _pct(total: int, dense: int) -> float:
    return 100.0 * (1.0 - total / dense)


def _key(widths, s: dict) -> str:
    return (f"{widths[1]}|{s['variant']}|{s['block']}|{s['patterns']}|"
            f"{s.get('residual', '')}|{s.get('sub_patterns', '')}")


def _done_keys() -> set[str]:
    if not RESULTS.exists():
        return set()
    keys = set()
    for line in RESULTS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add(_key(r["widths"], r["setting"]))
    return keys


def _baselines() -> dict[int, dict]:
    out = {}
    for line in BASELINES.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["widths"][1]] = r
    return out


def run_setting(widths, agg, x, y, s: dict, base: dict) -> dict:
    t0 = time.perf_counter()
    net = build_from_snapshot(
        agg, s["block"], s["patterns"],
        residual_mode=s.get("residual"),
        sub_block=s.get("sub_block"),
        n_sub_patterns=s.get("sub_patterns", 16))
    post_assign = net.loss(x, y)
    losses = finetune(net, x, y, steps=1000, lr=0.02)
    loss = losses[-1]
    agg_loss = base["agg_loss"]
    loss_2500 = None
    if widths[1] == 1024 and loss > agg_loss + 0.01:
        more = finetune(net, x, y, steps=1500, lr=0.02)
        loss_2500 = more[-1]
    st = net.storage()
    # repair: injure 30% of block pattern pointers, restore by repointing
    before = net.loss(x, y)
    hurt = net.injure_blocks(frac=0.3)
    injured = net.loss(x, y)
    t1 = time.perf_counter()
    net.restore_blocks(hurt)
    repair_ms = (time.perf_counter() - t1) * 1000.0
    restored = net.loss(x, y)
    return {
        "widths": widths,
        "setting": s,
        "connections": net.n_connections(),
        "agg_loss": agg_loss,
        "trim_loss": base["trim_loss"],
        "dense_loss": base["dense_loss"],
        "agg_gain_packed_pct": base["gain_packed_pct"],
        "post_assign_loss": post_assign,
        "loss": loss,
        "loss_2500": loss_2500,
        "parity": bool(loss <= agg_loss + 0.01),
        "parity_2500": (bool(loss_2500 <= 0.12478 + 0.01)
                        if loss_2500 is not None else None),
        "storage": st,
        "gain_packed_pct": _pct(st["bundle_packed"], st["dense_float32"]),
        "gain_stream_pct": _pct(st["bundle_stream"], st["dense_float32"]),
        "gain_record_pct": _pct(st["bundle_with_record"], st["dense_float32"]),
        "repair": {
            "before": before, "injured": injured, "restored": restored,
            "blocks_moved": len(hurt), "repair_ms": repair_ms,
            "exact": bool(abs(restored - before) < 1e-12),
        },
        "ledger_rows": len(net.ptable.ledger),
        "seconds": time.perf_counter() - t0,
    }


def _save_stage1(agg, path: Path) -> None:
    """Cache stage-1 state as plain arrays + JSON (no pickle)."""
    arrays = {}
    for li in range(len(agg.trims)):
        arrays[f"center_idx_{li}"] = agg.center_idx[li]
        arrays[f"center_kids_{li}"] = agg.center_kids[li]
        arrays[f"center_offsets_{li}"] = agg.center_offsets[li]
        arrays[f"trims_{li}"] = agg.trims[li]
        arrays[f"bias_trims_{li}"] = agg.bias_trims[li]
    np.savez(path.with_suffix(".npz"), **arrays)
    meta = {
        "widths": agg.widths,
        "bias_idx": agg.bias_idx, "bias_kids": agg.bias_kids,
        "bias_offsets": agg.bias_offsets,
        "kid_by_idx": {str(k): v for k, v in agg._kid_by_idx.items()},
        "table_k": agg.table.k,
        "entries": [[e.kid, e.value, e.authority, e.k_born, e.origin, e.uses]
                    for e in agg.table.entries],
        "ledger": [[r.k, r.neuron, r.from_kid, r.to_kid, r.authority, r.reason]
                   for r in agg.table.ledger],
    }
    path.with_suffix(".json").write_text(json.dumps(meta))


def _load_stage1(path: Path):
    import struct

    from .aggregate import AggregateNet
    from .derivation import DerivedPalette
    from .table import Entry, LedgerRow, WeightTable

    meta = json.loads(path.with_suffix(".json").read_text())
    arrays = np.load(path.with_suffix(".npz"), allow_pickle=False)
    net = object.__new__(AggregateNet)
    net.widths = meta["widths"]
    net.palette = DerivedPalette()
    net.rmax = net.palette.rmax
    net.step = net.palette.grid_step
    n_layers = len(net.widths) - 1
    net.center_idx = [arrays[f"center_idx_{li}"] for li in range(n_layers)]
    net.center_kids = [arrays[f"center_kids_{li}"] for li in range(n_layers)]
    net.center_offsets = [arrays[f"center_offsets_{li}"] for li in range(n_layers)]
    net.trims = [arrays[f"trims_{li}"] for li in range(n_layers)]
    net.bias_trims = [arrays[f"bias_trims_{li}"] for li in range(n_layers)]
    net.bias_idx = list(meta["bias_idx"])
    net.bias_kids = list(meta["bias_kids"])
    net.bias_offsets = list(meta["bias_offsets"])
    net._kid_by_idx = {int(k): v for k, v in meta["kid_by_idx"].items()}
    table = WeightTable()
    table.k = meta["table_k"]
    table.entries = [Entry(kid=e[0], value=e[1], authority=e[2],
                           k_born=e[3], origin=e[4], uses=e[5])
                     for e in meta["entries"]]
    table.ledger = [LedgerRow(k=r[0], neuron=r[1], from_kid=r[2],
                              to_kid=r[3], authority=r[4], reason=r[5])
                    for r in meta["ledger"]]
    table._by_value = {struct.pack("<f", e.value): e.kid
                       for e in table.entries}
    net.table = table
    return net


def _stage1(widths, x, y):
    """Stage-1 aggregate, cached to disk so restarts stay cheap."""
    cache = RESULTS.parent / f"stage1-cache-{widths[1]}"
    if cache.with_suffix(".npz").exists():
        return _load_stage1(cache)
    agg = train_stage1(widths, x, y, steps=1000, lr=0.02)
    _save_stage1(agg, cache)
    return agg


def main() -> None:
    x, y = data()
    bases = _baselines()
    done = _done_keys()
    print("TRIM DERIVATION BENCH - patterns as entries vs the 90.6% ceiling")
    print("question: 99% smaller (0.32 bits/conn) at parity? restore speed first")
    print(f"settings: {len(SETTINGS)} per width, {len(done)} already recorded")
    for widths in WIDTHS:
        w = widths[1]
        base = bases[w]
        agg = _stage1(widths, x, y)
        stage1_loss = agg.loss(x, y)
        print(f"\nwidth {w}: stage1 agg loss {stage1_loss:.5f} "
              f"(Dec 2 baseline {base['agg_loss']:.5f})")
        for s in settings_for_width(w):
            if _key(widths, s) in done:
                continue
            r = run_setting(widths, agg, x, y, s, base)
            with RESULTS.open("a") as f:
                f.write(json.dumps(r) + "\n")
            st = r["storage"]
            tag = (f"{s['variant']} B{s['block']} P{s['patterns']}"
                   + (f" {s['residual']}" if s.get("residual") else "")
                   + (f" sub{s['sub_patterns']}" if s.get("sub_patterns") else ""))
            print(f"  {tag}: loss {r['loss']:.5f} (assign {r['post_assign_loss']:.5f}) "
                  f"{r['gain_packed_pct']:.2f}% smaller, "
                  f"{st['bits_per_conn_packed']:.3f} bits/conn, "
                  f"parity={'Y' if r['parity'] else 'n'}, "
                  f"repair {r['repair']['repair_ms']:.2f} ms "
                  f"({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
