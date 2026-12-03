"""Serialize the derived bundle to a real file and reload it.

Neeraj Mishra's verification note (Dec 3, 2026): the 15,273-byte
figure was summed from component sizes in storage(); the bench
never wrote the model to a file. This module closes that gap: it
writes the exact packed streams storage() counts into one file,
reloads them into a fresh net, and the caller checks that the
reloaded loss is identical and the payload equals bundle_packed.

File layout (little-endian):
  magic b"TDV1"
  u16 n_layers, then (n_layers + 1) u32 widths
  u32 block_size, u8 rmax, u8 idx_bits, u32 live_patterns
  3 x f64 palette scalars (origin, grid_step, coarse_step) = 24 B
  five streams, each u32 length-prefixed:
    center pointers, offsets, bias trims, pattern table,
    pattern pointers

Payload (scalars + five streams) equals storage()["bundle_packed"]
by construction; the header is the only extra bytes in the file.
"""

from __future__ import annotations

import struct

import numpy as np

from .derivation import DerivedPalette
from .hybrid import pack_indices
from .trim_derivation import TrimDerivationNet, _bits_for

MAGIC = b"TDV1"
SHIFT = 3  # trim/offset values live in -3..+3, packed at 3 bits


def unpack_indices(data: bytes, bits: int, count: int) -> list[int]:
    """Inverse of pack_indices."""
    out = []
    acc, nbits = 0, 0
    mask = (1 << bits) - 1
    for byte in data:
        acc = (acc << 8) | byte
        nbits += 8
        while nbits >= bits and len(out) < count:
            nbits -= bits
            out.append((acc >> nbits) & mask)
    return out


def _live_remap(net: TrimDerivationNet) -> tuple[np.ndarray, list[np.ndarray]]:
    """Live patterns in first-appearance order + remapped assignments."""
    order: list[int] = []
    seen: dict[int, int] = {}
    remapped: list[np.ndarray] = []
    for a in net.assignments:
        flat = a.ravel()
        new = np.empty(flat.shape, dtype=np.int64)
        for i, v in enumerate(flat):
            v = int(v)
            if v not in seen:
                seen[v] = len(order)
                order.append(v)
            new[i] = seen[v]
        remapped.append(new.reshape(a.shape))
    patterns = net.patterns[np.array(order, dtype=np.int64)].astype(np.int8)
    return patterns, remapped


def serialize(net: TrimDerivationNet) -> bytes:
    assert net.residual_mode is None and net.sub_block is None, \
        "round-trip covers the pure-pattern variant"
    assert net.step == net.palette.grid_step
    patterns, assignments = _live_remap(net)
    live = len(patterns)
    idx_bits = net.palette.index_bits()
    ptr_bits = _bits_for(live)

    center_stream = pack_indices(
        [int(k) for c in net.center_idx for k in c] + list(net.bias_idx),
        idx_bits)
    offset_vals = ([int(v) for c in net.center_offsets for v in c]
                   + [int(v) for v in net.bias_offsets])
    assert all(-SHIFT <= v <= SHIFT for v in offset_vals)
    offset_stream = pack_indices([v + SHIFT for v in offset_vals], 3)
    bias_vals = [int(v) for b in net.bias_trims for v in b.ravel()]
    assert all(-SHIFT <= v <= SHIFT for v in bias_vals)
    bias_stream = pack_indices([v + SHIFT for v in bias_vals], 3)
    pattern_stream = pack_indices(
        [int(v) + SHIFT for v in patterns.ravel()], 3)
    ptr_stream = pack_indices(
        [int(v) for a in assignments for v in a.ravel()], ptr_bits)

    out = bytearray(MAGIC)
    out += struct.pack("<H", len(net.widths) - 1)
    out += struct.pack(f"<{len(net.widths)}I", *net.widths)
    out += struct.pack("<IBBI", net.block_size, net.rmax, idx_bits, live)
    out += struct.pack("<ddd", *net.palette.scalars())
    for stream in (center_stream, offset_stream, bias_stream,
                   pattern_stream, ptr_stream):
        out += struct.pack("<I", len(stream)) + stream
    return bytes(out)


def payload_bytes(net: TrimDerivationNet) -> int:
    """Bytes storage() counts: scalars + the five packed streams."""
    patterns, assignments = _live_remap(net)
    idx_bits = net.palette.index_bits()
    n_centers = sum(len(c) for c in net.center_idx) + len(net.bias_idx)
    n_bias = sum(b.size for b in net.bias_trims)
    n_ptrs = sum(a.size for a in assignments)
    return (net.palette.scalars_bytes()
            + len(pack_indices([0] * n_centers, idx_bits))
            + (n_centers * 3 + 7) // 8
            + (n_bias * 3 + 7) // 8
            + (len(patterns) * net.block_size * 3 + 7) // 8
            + len(pack_indices([0] * n_ptrs, _bits_for(len(patterns)))))


def deserialize(blob: bytes) -> TrimDerivationNet:
    assert blob[:4] == MAGIC
    pos = 4
    (n_layers,) = struct.unpack_from("<H", blob, pos)
    pos += 2
    widths = list(struct.unpack_from(f"<{n_layers + 1}I", blob, pos))
    pos += 4 * (n_layers + 1)
    block_size, rmax, idx_bits, live = struct.unpack_from("<IBBI", blob, pos)
    pos += 10
    origin, grid_step, coarse_step = struct.unpack_from("<ddd", blob, pos)
    pos += 24
    streams = []
    for _ in range(5):
        (n,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        streams.append(blob[pos:pos + n])
        pos += n
    center_s, offset_s, bias_s, pattern_s, ptr_s = streams

    net = TrimDerivationNet.__new__(TrimDerivationNet)
    net.widths = widths
    net.palette = DerivedPalette(origin=origin, grid_step=grid_step,
                                 rmax=rmax)
    net.palette.coarse_step = coarse_step
    net.step = grid_step
    net.rmax = rmax
    net.block_size = block_size
    net.residual_mode = None
    net.sub_block = None

    fan_outs = widths[1:]
    n_centers = sum(fan_outs) + n_layers
    centers = unpack_indices(center_s, idx_bits, n_centers)
    offsets = [v - SHIFT for v in unpack_indices(offset_s, 3, n_centers)]
    net.center_idx, net.center_offsets = [], []
    at = 0
    for fo in fan_outs:
        net.center_idx.append(np.array(centers[at:at + fo], dtype=np.int64))
        net.center_offsets.append(
            np.array(offsets[at:at + fo], dtype=np.int8))
        at += fo
    net.bias_idx = centers[at:at + n_layers]
    net.bias_offsets = offsets[at:at + n_layers]

    bias_vals = [v - SHIFT for v in unpack_indices(bias_s, 3, sum(fan_outs))]
    net.bias_trims, at = [], 0
    for fo in fan_outs:
        net.bias_trims.append(np.array(bias_vals[at:at + fo], dtype=np.int8))
        at += fo

    pat_vals = [v - SHIFT for v in unpack_indices(
        pattern_s, 3, live * block_size)]
    net.patterns = np.array(pat_vals, dtype=np.int8).reshape(live, block_size)

    ptr_bits = _bits_for(live)
    net.assignments, net._agg_trims = [], []
    shapes = []
    for li in range(n_layers):
        fo, fi = widths[li + 1], widths[li]
        n_blocks = int(np.ceil(fi / block_size))
        shapes.append((fo, n_blocks))
    ptr_vals = unpack_indices(ptr_s, ptr_bits,
                              sum(fo * nb for fo, nb in shapes))
    at = 0
    for li, (fo, nb) in enumerate(shapes):
        net.assignments.append(
            np.array(ptr_vals[at:at + fo * nb], dtype=np.int64)
            .reshape(fo, nb))
        at += fo * nb
        net._agg_trims.append(
            np.zeros((widths[li + 1], widths[li]), dtype=np.int8))
    return net
