# Trim Derivation Bench

Weights derived from a record, not stored per neuron. This bench measures how small a network gets when its weights are derived from a shared pattern table, and how fast it repairs when injured.

The headline row, recorded December 3, 2026:

| Setting | Result |
| --- | --- |
| Network | [1, 1024, 1024, 1], 1,052,673 connections |
| Encoding | 32 patterns, block 64, pattern pointers only |
| Bundle | **15,273 bytes** vs dense float32 4,210,692 |
| Gain | **99.64% smaller**, 0.116 bits per connection |
| Quality | loss 0.21478 vs aggregate 0.26282 (parity, ahead) |
| Repair | 30% of blocks injured, restored exact in 19.7 ms, zero gradient steps |

With-record sizes, stated exactly: the block-64 row's append-only record keeps all 387 minted patterns, so its with-record bundle is 52,849 bytes (98.74% smaller). The block-32 row mints exactly its 32 live patterns (zero waste): 25,139 bytes packed (99.40% smaller), 30,451 bytes with the full record kept (99.28% smaller). Both rows are in the sweep output; the headline above is the block-64 packed row.

32 patterns serve a million connections. Fewer patterns, better everything.

## Reproduce it

```bash
pip install -r requirements.txt
python3 reproduce_1024.py
```

One setting, run clean from scratch: train the aggregate (1,000 steps), cluster its trim blocks into 32 patterns, fine-tune under the codebook (1,000 steps), then injure 30% of the block pointers and restore them by repointing. Seeds are fixed (data 3, nets 11, build 5), so the run is deterministic. It prints every number and checks them: exit code 0 means the 99.64% row reproduced. Repair time varies by machine; exactness does not.

The default run loads the shipped stage-1 cache and finishes in minutes; add --from-scratch to retrain stage 1 as well (the slow part, roughly 30-45 minutes on a laptop CPU). NumPy is the only dependency.

The run also writes the bundle to a real file (`bundle-1024.tdv`, 15,325 bytes on disk: the 15,273-byte payload plus a 52-byte header), reloads it into a fresh network, and checks that the reloaded loss is identical and the payload equals the calculated bundle size. The size claim is a file, not arithmetic.

## Scope

This bench fits sin(2x) + 0.5·sin(5x) on 256 points and measures loss on those same points (no held-out set). It is a compression and repair benchmark: it proves the encoding holds a million connections in 15,273 bytes at parity quality and repairs exactly by repointing. It is not a language-model result; the language-model scale runs (to 1B) live in the KTN scaling work, not in this package.

## How it works

Three encodings stacked, each matched to a shape in the data:

- **Pattern table (dictionary encoding).** Trim blocks cluster into a small set of patterns minted once into an append-only record. Each block stores a 5-bit pointer to its pattern instead of 64 individual values. One glyph carries a whole 64-connection concept.
- **Center plus offset (frame-of-reference).** Rows decompose into a shared center from a derived palette plus a small stored offset, so clustered values cost a few bits.
- **Stream coding.** The packed pointer stream compresses further (13,709 bytes, 0.104 bits per connection).

Repair is repointing: injured blocks point back at their recorded patterns. No retraining, no gradient steps, and the restored loss matches the pre-injury loss digit for digit. Every move is a ledger row in the record.

## Files

- `reproduce_1024.py` — the one-row reproduction, with checks
- `pointer_table/` — the bench: record (`table.py`), derived palette (`derivation.py`), hybrid packing (`hybrid.py`), aggregate net (`aggregate.py`), trim derivation (`trim_derivation.py`, `train_trim_derivation.py`)

## License

AGPLv3. Copyright (C) 2026 Darren Hall, VOLSHi.

Paper: https://www.alphaxiv.org/abs/2611.knowledge-time-stateful-neuron
Site: https://volshi.com
