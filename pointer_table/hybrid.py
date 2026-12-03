"""Hybrid numeral encoding for the aggregate streams.

Darren's hybrid numeral idea (Nov 11, 2026): Roman-style compression,
one symbol carries its own magnitude (M = 1000, no placeholders),
subtractive shorthand instead of repetition. Applied to the aggregate
streams, the codec works in chunks:

- A coarse letter chunk carries magnitude: one token stands for a
  whole run or block, the way one Roman letter stands for a thousand.
- Small remainders ride as plain digits after the letter.

Trim stream tokens (lossless, byte counted):
  'Z' + varint(n)      a run of n zero trims (the common case)
  'R' + trim + varint  a run of one repeated nonzero trim
  'P' + varint(n) + packed bytes
                       a literal segment of n trims at 3 bits each,
                       one header for the whole segment so the codec
                       never loses to plain packing by more than a
                       few header bytes

Center index stream: each index becomes a hybrid numeral in text
form, letter for the high chunk, digits for the remainder, so a
person can read the transfer stream. The binary form packs the same
chunks; both sizes are reported, neither is hidden.
"""

from __future__ import annotations

import numpy as np

BLOCK = 8  # trims per literal block


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    n, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if not (b & 0x80):
            return n, pos
        shift += 7


def _run_at(flat: list[int], i: int) -> int:
    run = 1
    while i + run < len(flat) and flat[i + run] == flat[i]:
        run += 1
    return run


def _is_chunk_run(flat: list[int], i: int) -> int:
    """Run length at i if it earns a letter chunk, else 0."""
    run = _run_at(flat, i)
    if flat[i] == 0 and run >= 4:
        return run
    if flat[i] != 0 and run >= 5:
        return run
    return 0


def encode_trims(trims: np.ndarray, rmax: int = 3) -> bytes:
    """Encode a flat trim stream (-rmax..+rmax) as hybrid chunks."""
    flat = [int(t) for t in np.asarray(trims).ravel()]
    out = bytearray()
    i = 0
    while i < len(flat):
        run = _is_chunk_run(flat, i)
        if run:
            if flat[i] == 0:
                out += b"Z" + _varint(run)
            else:
                out += b"R" + bytes([flat[i] + rmax]) + _varint(run)
            i += run
            continue
        # literal segment: everything until the next chunk run
        j = i + 1
        while j < len(flat) and not _is_chunk_run(flat, j):
            j += 1
        seg = flat[i:j]
        out += b"P" + _varint(len(seg))
        acc, nbits = 0, 0
        for v in seg:
            acc = (acc << 3) | (v + rmax)
            nbits += 3
            while nbits >= 8:
                nbits -= 8
                out.append((acc >> nbits) & 0xFF)
        if nbits:
            out.append((acc << (8 - nbits)) & 0xFF)
        i = j
    return bytes(out)


def decode_trims(data: bytes, rmax: int = 3) -> list[int]:
    out: list[int] = []
    pos = 0
    base = 2 * rmax + 1
    while pos < len(data):
        tag = chr(data[pos])
        pos += 1
        if tag == "Z":
            n, pos = _read_varint(data, pos)
            out.extend([0] * n)
        elif tag == "R":
            t = data[pos] - rmax
            pos += 1
            n, pos = _read_varint(data, pos)
            out.extend([t] * n)
        elif tag == "P":
            count, pos = _read_varint(data, pos)
            nbytes = (count * 3 + 7) // 8
            acc = int.from_bytes(data[pos:pos + nbytes], "big")
            pos += nbytes
            total_bits = nbytes * 8
            for s in range(count):
                shift = total_bits - 3 * (s + 1)
                out.append(((acc >> shift) & 0x7) - rmax)
        else:
            raise ValueError(f"bad hybrid token {tag!r} at {pos - 1}")
    return out


def hybrid_numeral(n: int) -> str:
    """One index as a hybrid numeral: letter carries the high chunk
    (multiples of 26), digits carry the remainder. 137 -> 'E7':
    chunk 5 (E, the 5th letter), remainder 7, value 5*26+7."""
    if n < 26:
        return chr(ord("A") + n)
    hi, lo = divmod(n, 26)
    letters = ""
    h = hi
    while h > 0:
        h, r = divmod(h - 1, 26)
        letters = chr(ord("A") + r) + letters
    return f"{letters}{lo}"


def encode_indices_text(indices) -> str:
    return " ".join(hybrid_numeral(int(k)) for k in indices)


def pack_indices(indices, bits: int) -> bytes:
    """Binary form of the same chunks: indices packed at `bits` each."""
    acc, nbits, out = 0, 0, bytearray()
    for k in indices:
        acc = (acc << bits) | int(k)
        nbits += bits
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
    if nbits:
        out.append((acc << (8 - nbits)) & 0xFF)
    return bytes(out)
