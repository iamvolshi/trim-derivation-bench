"""LM mini-benchmark: derived vs dense on WikiText-103, held out.

Reviewers asked for a language-model number with a held-out test
set (Dec 3, 2026). The scale ladder (to 1B, Dec 1) answers at
scale; this bench answers in miniature, in this repo, runnable on
a CPU: the ladder's own 2-block / 4-head tied GPT family at width
512, trained on WikiText-103 with the GPT-2 tokenizer for the
ladder's token budget (131,072 tokens, batch 2x512, AdamW lr
0.001 wd 0.01, seed 11).

Two arms, same architecture, same init family, same budget:
  dense    plain float32 weights
  derived  Mode B derivation from the ladder code: every weight
           row derived from 5 group points (+1 bias point) on a
           1,000-level grid via straight-through estimation;
           only the points train. Gains seat at 0.9 at
           consolidations (steps 50, 100, 128), as on the ladder.

Reported: held-out perplexity on the WikiText-103 validation
split (20,480 tokens, never trained on), bundle bytes (dense
float32 vs packed 10-bit ranks + per-entry record metadata, the
ladder's accounting), and CPU inference speed three ways: dense,
derived rendering per forward, and derived rendered once (the
rendered matrices are then ordinary dense weights).

Requires torch + tokenizers (requirements-lm.txt). The core bench
stays NumPy-only; this module is the one exception, stated plainly.
"""

from __future__ import annotations

import hashlib
import io
import math
import time
import urllib.request
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 50257
CONTEXT = 512
LAYERS = 2
HEADS = 4
LEVELS = 1000
STEP = 0.2 / LEVELS
POINTS = 5
TRAIN_PREFIX_TOKENS = 270_000
VAL_PREFIX_TOKENS = 20_480
TOKENS_PER_STEP = 1024  # batch 2 x 512


# ---------- derivation (ladder Mode B, mirrored) ----------
def rank_tensor(x):
    return torch.floor((x.to(torch.float64).clamp(-0.1, 0.1) + 0.1)
                       / STEP).clamp(0, LEVELS - 1).to(torch.int64)


def decode_ranks(ranks):
    return -0.1 + (ranks.to(torch.float32) + 0.5) * STEP


def ste_points(x):
    bounded = x.clamp(-0.1, 0.1)
    hard = decode_ranks(rank_tensor(bounded))
    return bounded + (hard - bounded).detach()


def group_layout(kind, width):
    if kind == "linear":
        g = min(POINTS, width - 1)
        return [i % g for i in range(width - 1)] + [g], [0.0] * width
    if kind == "norm":
        return [0, 1], [1.0, 0.0]
    g = min(POINTS, width)
    return [i % g for i in range(width)], [0.0] * width


def grouped_points(initial, kind):
    index, centers = group_layout(kind, initial.shape[1])
    assignment = torch.tensor(index, dtype=torch.long)
    centers_t = torch.tensor(centers, dtype=torch.float32)
    residual = initial.float() - centers_t
    groups = int(assignment.max()) + 1
    sums = torch.zeros(initial.shape[0], groups)
    sums.index_add_(1, assignment, residual)
    counts = torch.bincount(assignment, minlength=groups).float()
    return (sums / counts).clamp(-0.1, 0.1)


class VolumeRows(nn.Module):
    """One record entry per row; the row's weights derive from points."""

    def __init__(self, kind, n, width, points):
        super().__init__()
        self.kind = kind
        self.n = n
        index, centers = group_layout(kind, width)
        self.group_count = max(index) + 1
        self.register_buffer("assignment",
                             torch.tensor(index, dtype=torch.long),
                             persistent=False)
        self.register_buffer("centers",
                             torch.tensor(centers, dtype=torch.float32),
                             persistent=False)
        self.points = nn.Parameter(points)
        self.register_buffer("gain", torch.ones(n))

    def matrix(self):
        return ste_points(self.points)[:, self.assignment] + self.centers

    def hard_matrix(self):
        """Rendered weights with no STE: decode ranks, expand groups."""
        return (decode_ranks(rank_tensor(self.points.detach()))
                [:, self.assignment] + self.centers)


def _reference_matrix(kind, n, w):
    if kind == "norm":
        m = torch.zeros(n, 2)
        m[:, 0] = 1.0
        return m
    if kind == "embedding":
        m = torch.empty(n, w)
        nn.init.normal_(m, 0.0, 0.02)
        return m
    m = torch.zeros(n, w)
    nn.init.normal_(m[:, :-1], 0.0, 0.02)
    return m


def _make_volume_rows(kind, n, width):
    initial = _reference_matrix(kind, n, width)
    return VolumeRows(kind, n, width, grouped_points(initial, kind))


class VolumeLinear(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def forward(self, x):
        m = self.rows.matrix()
        return F.linear(x, m[:, :-1], m[:, -1]) * self.rows.gain


class VolumeNorm(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def forward(self, x):
        m = self.rows.matrix()
        return F.layer_norm(x, (m.shape[0],), m[:, 0], m[:, 1])


def _block_forward(block, x):
    b, t, d = x.shape
    q, k, v = block.qkv(block.ln1(x)).chunk(3, dim=-1)
    q, k, v = (z.reshape(b, t, block.heads, d // block.heads).transpose(1, 2)
               for z in (q, k, v))
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + block.proj(a.transpose(1, 2).contiguous().view(b, t, d))
    return x + block.out(F.gelu(block.fc(block.ln2(x))))


class VolumeBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = HEADS
        self.ln1 = VolumeNorm(_make_volume_rows("norm", d, 2))
        self.qkv = VolumeLinear(_make_volume_rows("linear", 3 * d, d + 1))
        self.proj = VolumeLinear(_make_volume_rows("linear", d, d + 1))
        self.ln2 = VolumeNorm(_make_volume_rows("norm", d, 2))
        self.fc = VolumeLinear(_make_volume_rows("linear", 4 * d, d + 1))
        self.out = VolumeLinear(_make_volume_rows("linear", d, 4 * d + 1))

    def forward(self, x):
        return _block_forward(self, x)


class DerivedGPT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.token = _make_volume_rows("embedding", VOCAB, d)
        self.position = _make_volume_rows("embedding", CONTEXT, d)
        self.blocks = nn.ModuleList(VolumeBlock(d) for _ in range(LAYERS))
        self.final_ln = VolumeNorm(_make_volume_rows("norm", d, 2))

    def volume_rows(self):
        return [(n, m) for n, m in self.named_modules()
                if isinstance(m, VolumeRows)]

    def forward(self, x):
        t = x.shape[1]
        h = (F.embedding(x, self.token.matrix())
             + F.embedding(torch.arange(t, device=x.device),
                           self.position.matrix()))
        for block in self.blocks:
            h = block(h)
        h = self.final_ln(h)
        return F.linear(h, self.token.matrix()) * self.token.gain


class DenseBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = HEADS
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        return _block_forward(self, x)


class DenseGPT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.token = nn.Embedding(VOCAB, d)
        self.position = nn.Embedding(CONTEXT, d)
        self.blocks = nn.ModuleList(DenseBlock(d) for _ in range(LAYERS))
        self.final_ln = nn.LayerNorm(d)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        t = x.shape[1]
        h = (self.token(x)
             + self.position(torch.arange(t, device=x.device)))
        for block in self.blocks:
            h = block(h)
        return F.linear(self.final_ln(h), self.token.weight)


class RenderedGPT(DenseGPT):
    """Dense form of a derived model, rendered once.

    The derived head scales logits by per-row gain while the
    embedding lookup does not, so the rendered form unties the
    head matrix from the embedding matrix (head = embedding x
    gain). Storage stays the derived bundle; this is only the
    inference form.
    """

    def forward(self, x):
        t = x.shape[1]
        h = (self.token(x)
             + self.position(torch.arange(t, device=x.device)))
        for block in self.blocks:
            h = block(h)
        return F.linear(self.final_ln(h), self.head_weight)


def render_once(derived: DerivedGPT) -> RenderedGPT:
    """Materialize the derived weights into plain dense matrices.

    Render-once inference: pay the derivation cost a single time,
    then run ordinary dense forwards. Linear gains fold into the
    rows they scale; the tied head unties (see RenderedGPT).
    """
    dense = RenderedGPT(derived.d)
    with torch.no_grad():
        token_hard = derived.token.hard_matrix()
        dense.token.weight.copy_(token_hard)
        dense.register_buffer(
            "head_weight", token_hard * derived.token.gain[:, None])
        dense.position.weight.copy_(derived.position.hard_matrix())
        for db, vb in zip(dense.blocks, derived.blocks):
            for name in ("ln1", "ln2"):
                m = getattr(vb, name).rows.hard_matrix()
                getattr(db, name).weight.copy_(m[:, 0])
                getattr(db, name).bias.copy_(m[:, 1])
            for name in ("qkv", "proj", "fc", "out"):
                rows = getattr(vb, name).rows
                m = rows.hard_matrix() * rows.gain[:, None]
                getattr(db, name).weight.copy_(m[:, :-1])
                getattr(db, name).bias.copy_(m[:, -1])
        m = derived.final_ln.rows.hard_matrix()
        dense.final_ln.weight.copy_(m[:, 0])
        dense.final_ln.bias.copy_(m[:, 1])
    dense.eval()
    return dense


# ---------- data ----------
def load_tokens(train_n=TRAIN_PREFIX_TOKENS, val_n=VAL_PREFIX_TOKENS):
    """WikiText-103 raw, GPT-2 BPE. Train prefix for training,
    validation-split prefix held out for perplexity.

    Tokenized prefixes cache under .lm-cache/ (gitignored) so the
    download and BPE pass happen once.
    """
    from pathlib import Path

    cache = Path(__file__).resolve().parents[1] / ".lm-cache"
    cache_file = cache / f"tokens-{train_n}-{val_n}.npz"
    if cache_file.exists():
        z = np.load(cache_file)
        train, val = z["train"], z["val"]
        sha = lambda a: hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
        return train, val, {
            "source": "Salesforce/wikitext wikitext-103-raw-v1 parquet "
                      "(rows joined with newline), GPT-2 tokenizer.json "
                      "BPE (cached tokens)",
            "train_tokens_available": int(len(train)),
            "val_tokens_available": int(len(val)),
            "train_sha256": sha(train),
            "val_sha256": sha(val),
        }
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_path = hf_hub_download("gpt2", "tokenizer.json")
    enc = Tokenizer.from_file(tok_path)

    def split_text(filename: str, min_chars: int = 2_000_000) -> str:
        """Join parquet text rows with newlines, in file order,
        until min_chars collected (mirrors the ladder's datasets
        streaming order)."""
        import pyarrow.parquet as pq

        path = hf_hub_download("Salesforce/wikitext", filename,
                               repo_type="dataset")
        table = pq.read_table(path, columns=["text"])
        rows, total = [], 0
        for row in table.column("text").to_pylist():
            rows.append(row)
            total += len(row) + 1
            if total >= min_chars:
                break
        return "\n".join(rows)

    train_text = split_text(
        "wikitext-103-raw-v1/train-00000-of-00002.parquet")
    val_text = split_text(
        "wikitext-103-raw-v1/validation-00000-of-00001.parquet")

    def encode_prefix(text, n):
        # encode in chunks until n tokens collected
        ids: list[int] = []
        chunk = 200_000
        for s in range(0, len(text), chunk):
            ids.extend(enc.encode(text[s:s + chunk]).ids)
            if len(ids) >= n:
                break
        return np.array(ids[:n], dtype=np.int64)

    train = encode_prefix(train_text, train_n)
    val = encode_prefix(val_text, val_n)
    cache.mkdir(exist_ok=True)
    np.savez(cache_file, train=train, val=val)
    sha = lambda a: hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
    info = {
        "source": "Salesforce/wikitext wikitext-103-raw-v1 parquet "
                  "(rows joined with newline), GPT-2 tokenizer.json BPE",
        "train_tokens_available": int(len(train)),
        "val_tokens_available": int(len(val)),
        "train_sha256": sha(train),
        "val_sha256": sha(val),
    }
    return train, val, info


def make_batch(data, start):
    x = np.stack([data[start + i * CONTEXT:start + (i + 1) * CONTEXT]
                  for i in range(2)]).astype(np.int64)
    y = np.stack([data[start + i * CONTEXT + 1:start + (i + 1) * CONTEXT + 1]
                  for i in range(2)]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def loss_fn(model, xy):
    x, y = xy
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1))


@torch.no_grad()
def heldout_perplexity(model, val, n_batches=20):
    model.eval()
    losses = [float(loss_fn(model, make_batch(val, TOKENS_PER_STEP * i)))
              for i in range(n_batches)]
    mean = float(np.mean(losses))
    return {"val_loss": mean, "perplexity": math.exp(mean),
            "val_tokens_scored": n_batches * TOKENS_PER_STEP}


# ---------- accounting ----------
def derived_bundle_bytes(model: DerivedGPT) -> dict:
    """Ladder accounting: 10-bit packed ranks + 48 B/entry record
    metadata (KID 24 + authority 4 + injury 12 + k/seq 8)."""
    entries = 0
    scalars = 0
    for _, layer in model.volume_rows():
        entries += layer.n
        scalars += int(layer.points.numel())
    rank_bytes = (scalars * 10 + 7) // 8
    meta_bytes = entries * 48
    return {
        "entries": entries,
        "trainable_scalars": scalars,
        "rank_bytes": rank_bytes,
        "record_meta_bytes": meta_bytes,
        "bundle_bytes": rank_bytes + meta_bytes,
    }


def dense_bundle_bytes(model: DenseGPT) -> dict:
    params = sum(p.numel() for p in model.parameters())
    return {"params": int(params), "float32_bytes": int(params) * 4,
            "float16_bytes": int(params) * 2}


@torch.no_grad()
def inference_speed(model, val, warmup=2, reps=8) -> dict:
    model.eval()
    x, _ = make_batch(val, 0)
    for _ in range(warmup):
        model(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    dt = time.perf_counter() - t0
    tokens = reps * TOKENS_PER_STEP
    return {"tokens_per_sec": tokens / dt, "ms_per_batch": dt / reps * 1000,
            "reps": reps, "batch_tokens": TOKENS_PER_STEP}


# ---------- training ----------
def train_arm(name, model, train, val, steps=128, consolidate=False):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001,
                            weight_decay=0.01, foreach=False)
    curve = {}
    t0 = time.perf_counter()
    for step in range(steps + 1):
        if consolidate and step == steps:
            for _, layer in model.volume_rows():
                layer.gain.fill_(0.9)
        if step in (0, steps // 2, steps):
            hp = heldout_perplexity(model, val, n_batches=4)
            curve[step] = hp["val_loss"]
            print(f"[{name}] step {step} tokens {step * TOKENS_PER_STEP} "
                  f"val_loss {hp['val_loss']:.5f}", flush=True)
            model.train()
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, make_batch(train, step * TOKENS_PER_STEP))
        assert bool(torch.isfinite(loss)), f"{name}: nonfinite loss"
        loss.backward()
        opt.step()
        done = step + 1
        if consolidate and done % 50 == 0 and done < steps:
            for _, layer in model.volume_rows():
                layer.gain.fill_(0.9)
    return curve, time.perf_counter() - t0


def run_lm_bench(width: int = 512, steps: int = 128, seed: int = 11) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, val, info = load_tokens()
    print(f"data: {info}", flush=True)

    torch.manual_seed(seed)
    dense = DenseGPT(width)
    dense_curve, dense_secs = train_arm("dense", dense, train, val,
                                        steps=steps)
    dense_hp = heldout_perplexity(dense, val, n_batches=20)

    torch.manual_seed(seed)
    derived = DerivedGPT(width)
    derived_curve, derived_secs = train_arm("derived", derived, train, val,
                                            steps=steps, consolidate=True)
    derived_hp = heldout_perplexity(derived, val, n_batches=20)

    rendered = render_once(derived)
    with torch.no_grad():
        x, _ = make_batch(val, 0)
        diff = float((rendered(x) - derived(x)).abs().max())

    d_bundle = dense_bundle_bytes(dense)
    v_bundle = derived_bundle_bytes(derived)
    gain = 100.0 * (1.0 - v_bundle["bundle_bytes"] / d_bundle["float32_bytes"])
    gain_ranks = 100.0 * (1.0 - v_bundle["rank_bytes"]
                          / d_bundle["float32_bytes"])
    result = {
        "config": {
            "width": width, "layers": LAYERS, "heads": HEADS,
            "context": CONTEXT, "vocab": VOCAB, "tied_embeddings": True,
            "steps": steps, "tokens_trained": steps * TOKENS_PER_STEP,
            "batch": "2x512", "optimizer": "AdamW lr 0.001 wd 0.01",
            "seed": seed, "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "data": info,
        "dense": {
            "curve_val_loss": dense_curve,
            "heldout": dense_hp,
            "bundle": d_bundle,
            "train_seconds": dense_secs,
            "inference": inference_speed(dense, val),
        },
        "derived": {
            "curve_val_loss": derived_curve,
            "heldout": derived_hp,
            "bundle": v_bundle,
            "train_seconds": derived_secs,
            "inference_render_per_forward": inference_speed(derived, val),
            "inference_render_once": inference_speed(rendered, val),
            "render_once_max_logit_diff": diff,
        },
        "gain_bundle_pct": gain,
        "gain_ranks_only_pct": gain_ranks,
        "heldout_loss_gap_derived_minus_dense":
            derived_hp["val_loss"] - dense_hp["val_loss"],
    }
    return result
