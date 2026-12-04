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
| Held-out quality | 0.25711 vs aggregate 0.29608 on 1,024 fresh points never trained on (parity holds, ahead) |
| Repair | 30% of blocks injured, restored exact in 19.7 ms, zero gradient steps |
| Blind repair | 5,192 silent corruptions across 5 classes, 5,192 detected from the record, restored exact, verify 73.1 ms + repair 75.9 ms, zero gradient steps |

With-record sizes, stated exactly: the block-64 row's append-only record keeps all 387 minted patterns, so its with-record bundle is 52,849 bytes (98.74% smaller). The block-32 row mints exactly its 32 live patterns (zero waste): 25,139 bytes packed (99.40% smaller), 30,451 bytes with the full record kept (99.28% smaller). Both rows are in the sweep output; the headline above is the block-64 packed row.

32 patterns serve a million connections. Fewer patterns, better everything.

## Reproduce it

```bash
pip install -r requirements.txt
python3 reproduce_1024.py
python3 strengthen_1024.py
python3 -m unittest tests.test_strengthening
```

`reproduce_1024.py` is the headline row. `strengthen_1024.py` adds held-out scoring, blind repair, and the tiny-net row on the same setting and writes `strengthen-results.json`. The unit tests cover all four strengthenings at small scale (the LM test skips itself when torch is absent).

One setting, run clean from scratch: train the aggregate (1,000 steps), cluster its trim blocks into 32 patterns, fine-tune under the codebook (1,000 steps), then injure 30% of the block pointers and restore them by repointing. Seeds are fixed (data 3, nets 11, build 5), so the run is deterministic. It prints every number and checks them: exit code 0 means the 99.64% row reproduced. Repair time varies by machine; exactness does not.

The default run loads the shipped stage-1 cache and finishes in minutes; add --from-scratch to retrain stage 1 as well (the slow part, roughly 30-45 minutes on a laptop CPU). NumPy is the only dependency.

The run also writes the bundle to a real file (`bundle-1024.tdv`, 15,325 bytes on disk: the 15,273-byte payload plus a 52-byte header), reloads it into a fresh network, and checks that the reloaded loss is identical and the payload equals the calculated bundle size. The size claim is a file, not arithmetic.

## Held-out scoring

The first version of this bench scored loss on its own 256 training points. Reviewers called that out, correctly. Every row now also scores 1,024 fresh points from the same function (seed 103), never used in any training step. Recorded December 4, 2026 (`strengthen_1024.py`, `strengthen-results.json`):

| Row | Bytes | Train loss | Held-out loss |
| --- | ---: | ---: | ---: |
| Dense float32 (1,000 steps, lr 0.001) | 4,210,692 | 0.19494 | 0.22585 |
| Aggregate (stage 1, 1,000 steps) | 397,599 | 0.26282 | 0.29608 |
| Trim derivation (block 64, 32 patterns) | **15,273** | 0.21478 | **0.25711** |

Parity holds on held-out points: trim derivation stays ahead of the aggregate it derived from (0.25711 vs 0.29608), and sits 0.03126 behind full-precision dense at 99.64% smaller. The dense learning rate was chosen by a 300-step train-loss probe over {0.02, 0.005, 0.002, 0.001}; lr 0.02 diverges at this width (train loss 35.0), 0.001 won the probe. The dense row is the quality ceiling at 275x the bytes, stated plainly.

## Blind repair

The first repair test injured blocks through the record's own API, so restore knew the list. Reviewers called that an undo. The blind test removes the list: the standing state is sealed to an external anchor (hashes held outside the net), then live memory is corrupted silently, bypassing every API, in five classes:

| Corruption class | Sites | Detected |
| --- | ---: | ---: |
| Block pointers flipped (assignments + KIDs consistent) | 5,139 | 5,139 |
| Row center pointers flipped (index + KID consistent) | 24 | 24 |
| Bias trim values altered (packed metadata) | 24 | 24 |
| Pattern values altered in the live array | 2 | 2 |
| Pattern index-to-KID map entries swapped | 3 | 3 |
| **Total** | **5,192** | **5,192 (100%)** |

Detection uses only the record and the anchor: per-block standing KIDs from the pattern ledger, standing center KIDs from the center ledger, pattern values from record entries, anchor digests for the metadata streams. A clean net verifies with zero false positives. Repair repoints to the standing state (ledger rows, docked authority, the scar stays), restores pattern values from record entries and metadata from the sealed bundle. Loss went 0.21478 to 2.53422 under corruption and back to 0.21478, digit for digit. Verify 73.1 ms, repair 75.9 ms, zero gradient steps. After repair, verification is clean again.

## The tiny-net row

Reviewers fit this curve with a 97-parameter net. That row belongs in the table, so here it is: widths [1, 8, 8, 1], exactly 97 parameters, 388 bytes float32, trained under the bench protocol and 20x past it.

| Row | Bytes | Train loss | Held-out loss | Record | Repair | Flip |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Tiny net, 1,000 steps | 388 | 0.20037 | 0.23478 | n/a | n/a | n/a |
| Tiny net, 20,000 steps | 388 | 0.15714 | 0.19783 | n/a | n/a | n/a |
| Trim derivation, 1,052,673 connections | 15,273 | 0.21478 | 0.25711 | yes | exact, 0 steps | yes |

Plain reading: on a one-dimensional curve, the tiny net is the right-sized tool and wins per byte. This bench never claimed otherwise. The claim is that a million connections derive from a 15,273-byte record at parity with the model they derived from, and that the record buys operations a weight-only net cannot do at any size. The n/a cells are the point: a dense net's weights are the only copy of its state, so there is no standing record to restore from, no repair by repointing, and no alternate recorded state to flip to. Injured the same way (30% of weights zeroed: 24 weights, loss 0.15714 to 1.07531), the tiny net's only recovery is retraining: 1,189 gradient steps to get back within 0.01 of its pre-injury loss. The derived net recovers in 0 steps by repointing, at 1024 wide and at every width. At language-model scale the tiny net cannot play at all; the ladder (to 1B) and the mini-benchmark below are that evidence.

## LM mini-benchmark

`lm_bench.py` runs the ladder's own 2-block, 4-head tied GPT family at width 512 on WikiText-103 with the GPT-2 tokenizer: 131,072 training tokens (the ladder budget, batch 2x512, AdamW lr 0.001), held-out perplexity on 20,480 validation-split tokens, dense vs Mode B derived (5 group points per row on a 1,000-level grid, gains seated at consolidations). It reports bundle bytes under the ladder's accounting (10-bit packed ranks + 48 bytes per record entry) and CPU inference speed three ways: dense, derived rendering per forward, and derived rendered once. Run it with `pip install -r requirements-lm.txt && python3 lm_bench.py`; it writes `lm-results.json`. The core bench stays NumPy-only; the LM bench is the one torch exception, stated plainly. The scale evidence (1M to 1B, storage crossing, quality wins at 100M+) lives in the KTN scaling work; this mini-benchmark is the same protocol at a size anyone can rerun on a CPU.

## Scope

This bench fits sin(2x) + 0.5·sin(5x) on 256 points and measures loss on those points plus 1,024 held-out points. The task is heavily overparameterized at 1024 wide, parity rests on trim blocks clustering tightly (task-dependent), and a 97-parameter net beats every wide row on this curve per byte. What the bench proves: the encoding holds a million connections in 15,273 bytes at parity quality on training and held-out points, repairs exactly by repointing, and detects and restores silent corruption from the record alone. The language-model scale runs (to 1B) live in the KTN scaling work; the LM mini-benchmark above reruns the ladder protocol at width 512.

## How it works

Three encodings stacked, each matched to a shape in the data:

- **Pattern table (dictionary encoding).** Trim blocks cluster into a small set of patterns minted once into an append-only record. Each block stores a 5-bit pointer to its pattern instead of 64 individual values. One glyph carries a whole 64-connection concept.
- **Center plus offset (frame-of-reference).** Rows decompose into a shared center from a derived palette plus a small stored offset, so clustered values cost a few bits.
- **Stream coding.** The packed pointer stream compresses further (13,709 bytes, 0.104 bits per connection).

Repair is repointing: injured blocks point back at their recorded patterns. No retraining, no gradient steps, and the restored loss matches the pre-injury loss digit for digit. Every move is a ledger row in the record.

## Files

- `reproduce_1024.py`: the one-row reproduction, with checks (now including held-out scoring)
- `strengthen_1024.py`: held-out scoring, blind repair, and the tiny-net row on the headline setting; writes `strengthen-results.json`
- `lm_bench.py`: the LM mini-benchmark (dense vs derived, held-out perplexity); writes `lm-results.json`
- `pointer_table/`: the bench: record (`table.py`), derived palette (`derivation.py`), hybrid packing (`hybrid.py`), aggregate net (`aggregate.py`), trim derivation (`trim_derivation.py`, `train_trim_derivation.py`), held-out scoring (`heldout.py`), blind repair (`blind_repair.py`), tiny-net baseline (`tiny_baseline.py`), LM bench (`lm_bench.py`)
- `tests/`: unit tests for the strengthening (held-out, blind repair, tiny baseline, LM smoke, round-trip invariant): `python3 -m unittest tests.test_strengthening`

## License

AGPLv3. Copyright (C) 2026 Darren Hall, VOLSHi.

Paper: https://www.alphaxiv.org/abs/2611.knowledge-time-stateful-neuron
Site: https://volshi.com
