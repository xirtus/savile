#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Clean-room Python/PyTorch mirror and self-supervised physics-energy trainer
# for Savile's `NedoNet` (113,574 params, width=96, depth=1).
#
# Architecture adapted from NeDO (Neural Deformable Optimizer, Apache-2.0):
#   https://github.com/zhojyu/nedo (commit c9134bfb, arXiv:2612.31513)
# Zero SMPL/HOOD/ContourCraft assets or checkpoints are used or referenced.

"""NEDO0001 weight codec, parity verifier, and self-supervised PyTorch trainer.

Examples:
    # Verify exact numerical parity against Rust fixture (works with or without PyTorch):
    python3 tools/train_nedo.py --verify-parity target/nedo_fixture.bin

    # Train self-supervised on Savile/foreplay-people exported JSON mesh data (GPU/CPU):
    python3 tools/train_nedo.py --data exported_meshes.json --device auto --steps 500 \\
        --save-every 100 --checkpoint-dir checkpoints --export nedo_weights.bin

    # Quick synthetic smoke training run (requires PyTorch):
    python3 tools/train_nedo.py --synthetic --device cpu --steps 20 --export /tmp/nedo.bin

    # On Colab T4, optional `--amp` enables fp16 autocast; default is fp32 for stability.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
from typing import Any

NEDO_MAGIC = b"NEDO0001"
NEDO_VERSION = 1
NEDO_PARAM_COUNT = 113_574
NEDO_IN_FEATURES = 9
NEDO_WIDTH = 96
NEDO_OUT_FEATURES = 3
NEDO_DEPTH = 1
NEDO_HEADER_BYTES = 32
NEDO_WEIGHTS_BYTES = NEDO_HEADER_BYTES + NEDO_PARAM_COUNT * 4
MIN_LOG_SCALE = -20.0
DEFAULT_INITIAL_SCALE = 1.0e-4
LN_EPS = 1.0e-5
F32_TINY = 1.1754943508222875e-38  # torch.finfo(torch.float32).tiny

FIXTURE_MAGIC = b"NFIX0001"
FIXTURE_VERSION = 1

# Exact PyTorch state_dict parameter order matching `OFFSETS` in `src/nedo.rs`.
LAYER_SPEC: list[tuple[str, tuple[int, ...]]] = [
    ("encoder.0.weight", (NEDO_WIDTH, NEDO_IN_FEATURES)),
    ("encoder.0.bias", (NEDO_WIDTH,)),
    ("encoder.2.weight", (NEDO_WIDTH, NEDO_WIDTH)),
    ("encoder.2.bias", (NEDO_WIDTH,)),
    ("blocks.0.norm1.weight", (NEDO_WIDTH,)),
    ("blocks.0.norm1.bias", (NEDO_WIDTH,)),
    ("blocks.0.projection.weight", (NEDO_WIDTH, NEDO_WIDTH)),
    ("blocks.0.projection.bias", (NEDO_WIDTH,)),
    ("blocks.0.norm2.weight", (NEDO_WIDTH,)),
    ("blocks.0.norm2.bias", (NEDO_WIDTH,)),
    ("blocks.0.mlp.0.weight", (4 * NEDO_WIDTH, NEDO_WIDTH)),
    ("blocks.0.mlp.0.bias", (4 * NEDO_WIDTH,)),
    ("blocks.0.mlp.2.weight", (NEDO_WIDTH, 4 * NEDO_WIDTH)),
    ("blocks.0.mlp.2.bias", (NEDO_WIDTH,)),
    ("output_norm.weight", (NEDO_WIDTH,)),
    ("output_norm.bias", (NEDO_WIDTH,)),
    ("direction_head.0.weight", (NEDO_WIDTH, NEDO_WIDTH)),
    ("direction_head.0.bias", (NEDO_WIDTH,)),
    ("direction_head.2.weight", (NEDO_OUT_FEATURES, NEDO_WIDTH)),
    ("direction_head.2.bias", (NEDO_OUT_FEATURES,)),
    ("scale_head.0.weight", (NEDO_WIDTH, NEDO_WIDTH)),
    ("scale_head.0.bias", (NEDO_WIDTH,)),
    ("scale_head.2.weight", (NEDO_OUT_FEATURES, NEDO_WIDTH)),
    ("scale_head.2.bias", (NEDO_OUT_FEATURES,)),
]


def _layer_offsets() -> dict[str, tuple[int, int, tuple[int, ...]]]:
    offsets: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    cur = 0
    for name, shape in LAYER_SPEC:
        size = 1
        for d in shape:
            size *= d
        offsets[name] = (cur, cur + size, shape)
        cur += size
    if cur != NEDO_PARAM_COUNT:
        raise AssertionError(f"internal layout mismatch: {cur} != {NEDO_PARAM_COUNT}")
    return offsets


LAYER_OFFSETS = _layer_offsets()


# ---------------------------------------------------------------------------
# NEDO0001 binary weight codec (pure Python stdlib)
# ---------------------------------------------------------------------------


def encode_nedo_weights(weights: list[float] | tuple[float, ...]) -> bytes:
    """Encodes 113,574 finite float32 weights into the certified NEDO0001 format."""
    if len(weights) != NEDO_PARAM_COUNT:
        raise ValueError(f"expected {NEDO_PARAM_COUNT} weights, got {len(weights)}")
    for idx, val in enumerate(weights):
        if not math.isfinite(val):
            raise ValueError(f"non-finite weight at index {idx}: {val}")
    header = struct.pack(
        "<8sIIIIII",
        NEDO_MAGIC,
        NEDO_VERSION,
        NEDO_PARAM_COUNT,
        NEDO_IN_FEATURES,
        NEDO_WIDTH,
        NEDO_OUT_FEATURES,
        NEDO_DEPTH,
    )
    payload = struct.pack(f"<{NEDO_PARAM_COUNT}f", *weights)
    out = header + payload
    if len(out) != NEDO_WEIGHTS_BYTES:
        raise AssertionError(f"unexpected encoded size: {len(out)}")
    return out


def decode_nedo_weights(data: bytes) -> list[float]:
    """Validates and decodes a NEDO0001 byte buffer into 113,574 finite floats."""
    if len(data) < NEDO_HEADER_BYTES:
        raise ValueError("NEDO0001 buffer truncated before end of 32-byte header")
    magic, version, param_count, in_dim, hidden_dim, out_dim, depth = struct.unpack(
        "<8sIIIIII", data[:NEDO_HEADER_BYTES]
    )
    if magic != NEDO_MAGIC:
        raise ValueError(f"invalid NEDO0001 magic: {magic!r}")
    if version != NEDO_VERSION:
        raise ValueError(f"unsupported NEDO0001 version: {version}")
    if param_count != NEDO_PARAM_COUNT:
        raise ValueError(f"param_count mismatch: {param_count} != {NEDO_PARAM_COUNT}")
    if in_dim != NEDO_IN_FEATURES:
        raise ValueError(f"input_dim mismatch: {in_dim} != {NEDO_IN_FEATURES}")
    if hidden_dim != NEDO_WIDTH:
        raise ValueError(f"hidden_dim mismatch: {hidden_dim} != {NEDO_WIDTH}")
    if out_dim != NEDO_OUT_FEATURES:
        raise ValueError(f"output_dim mismatch: {out_dim} != {NEDO_OUT_FEATURES}")
    if depth != NEDO_DEPTH:
        raise ValueError(f"depth mismatch: {depth} != {NEDO_DEPTH}")
    if len(data) != NEDO_WEIGHTS_BYTES:
        raise ValueError(f"payload length mismatch: {len(data)} != {NEDO_WEIGHTS_BYTES}")
    weights = list(struct.unpack(f"<{NEDO_PARAM_COUNT}f", data[NEDO_HEADER_BYTES:]))
    for idx, val in enumerate(weights):
        if not math.isfinite(val):
            raise ValueError(f"non-finite weight at index {idx}: {val}")
    return weights


def save_nedo_weights(path: str | pathlib.Path, weights: list[float]) -> None:
    p = pathlib.Path(path)
    if p.parent and str(p.parent) != ".":
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_nedo_weights(weights))


def load_nedo_weights(path: str | pathlib.Path) -> list[float]:
    return decode_nedo_weights(pathlib.Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Graph helpers & NFIX0001 parity fixture reader (pure Python stdlib)
# ---------------------------------------------------------------------------


def build_mesh_graph(edges: list[tuple[int, int]], n_verts: int) -> dict[str, Any]:
    """Mirrors `MeshGraph::from_edges` in `src/nedo.rs`."""
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        if 0 <= a < n_verts and 0 <= b < n_verts and a != b:
            adj[a].append(b)
            adj[b].append(a)
            ra, rb = find(a), find(b)
            if ra != rb:
                lo, hi = (ra, rb) if ra < rb else (rb, ra)
                parent[hi] = lo

    row_ptr = [0]
    neighbors: list[int] = []
    for row in adj:
        row.sort()
        neighbors.extend(row)
        row_ptr.append(len(neighbors))

    root_to_comp = [-1] * n_verts
    component_ids = [0] * n_verts
    component_lengths: list[int] = []
    for v in range(n_verts):
        r = find(v)
        if root_to_comp[r] < 0:
            root_to_comp[r] = len(component_lengths)
            component_lengths.append(0)
        cid = root_to_comp[r]
        component_ids[v] = cid
        component_lengths[cid] += 1
    if n_verts == 0:
        component_lengths.append(0)

    return {
        "adj": adj,
        "neighbors": neighbors,
        "row_ptr": row_ptr,
        "component_ids": component_ids,
        "component_lengths": component_lengths,
        "num_components": max(1, len(component_lengths)),
    }


def load_parity_fixture(path: str | pathlib.Path) -> dict[str, Any]:
    data = pathlib.Path(path).read_bytes()
    off = 0
    if len(data) < 28:
        raise ValueError("NFIX0001 fixture truncated before header")
    magic, version, n_verts, n_edges, n_comp, weights_len = struct.unpack_from(
        "<8sIIIII", data, off
    )
    off += 28
    if magic != FIXTURE_MAGIC or version != FIXTURE_VERSION:
        raise ValueError(f"invalid NFIX0001 header: {magic!r} v{version}")
    weights_blob = data[off : off + weights_len]
    off += weights_len
    weights = decode_nedo_weights(weights_blob)

    def take_u32(count: int) -> tuple[int, ...]:
        nonlocal off
        vals = struct.unpack_from(f"<{count}I", data, off)
        off += 4 * count
        return vals

    def take_vec3s(count: int) -> list[list[float]]:
        nonlocal off
        vals = struct.unpack_from(f"<{count * 3}f", data, off)
        off += 12 * count
        return [[vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]] for i in range(count)]

    def take_f32s(count: int) -> list[float]:
        nonlocal off
        vals = list(struct.unpack_from(f"<{count}f", data, off))
        off += 4 * count
        return vals

    edge_raw = take_u32(n_edges * 2)
    edges = [(edge_raw[i * 2], edge_raw[i * 2 + 1]) for i in range(n_edges)]
    pinned = [b != 0 for b in data[off : off + n_verts]]
    off += n_verts
    gradient = take_vec3s(n_verts)
    last_gradient = take_vec3s(n_verts)
    last_update = take_vec3s(n_verts)
    log_scale = take_vec3s(n_comp)
    expected_moves = take_vec3s(n_verts)
    expected_directions = take_vec3s(n_verts)
    expected_alpha = take_f32s(n_comp)
    expected_log_scale = take_vec3s(n_comp)

    if off != len(data):
        raise ValueError(f"trailing bytes in fixture: consumed {off} of {len(data)}")

    return {
        "weights": weights,
        "n_verts": n_verts,
        "edges": edges,
        "n_comp": n_comp,
        "pinned": pinned,
        "gradient": gradient,
        "last_gradient": last_gradient,
        "last_update": last_update,
        "log_scale": log_scale,
        "expected_moves": expected_moves,
        "expected_directions": expected_directions,
        "expected_alpha": expected_alpha,
        "expected_log_scale": expected_log_scale,
    }


def _soft_clip(v: float) -> float:
    return 10.0 * math.tanh(v / 10.0)


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _linear(x: list[list[float]], weights: list[float], w_name: str, b_name: str) -> list[list[float]]:
    ws, we, (out_d, in_d) = LAYER_OFFSETS[w_name]
    bs, be, _ = LAYER_OFFSETS[b_name]
    wt = weights[ws:we]
    bias = weights[bs:be]
    out: list[list[float]] = []
    for row in x:
        y = [0.0] * out_d
        for o in range(out_d):
            acc = bias[o]
            base = o * in_d
            for c in range(in_d):
                acc += wt[base + c] * row[c]
            y[o] = acc
        out.append(y)
    return out


def _layer_norm(x: list[list[float]], weights: list[float], w_name: str, b_name: str) -> list[list[float]]:
    ws, we, (width,) = LAYER_OFFSETS[w_name]
    bs, be, _ = LAYER_OFFSETS[b_name]
    gamma = weights[ws:we]
    beta = weights[bs:be]
    out: list[list[float]] = []
    for row in x:
        mean = sum(row) / width
        var = sum((v - mean) ** 2 for v in row) / width
        inv_std = 1.0 / math.sqrt(var + LN_EPS)
        out.append([(row[c] - mean) * inv_std * gamma[c] + beta[c] for c in range(width)])
    return out


def reference_forward_stdlib(
    weights: list[float],
    gradient: list[list[float]],
    last_gradient: list[list[float]],
    last_update: list[list[float]],
    log_scale: list[list[float]],
    pinned: list[bool],
    graph: dict[str, Any],
) -> dict[str, Any]:
    """Pure-stdlib f64 mirror of `NedoNet::forward` for dependency-free CI parity checks."""
    n = len(gradient)
    n_comp = graph["num_components"]
    cids = graph["component_ids"]
    clens = graph["component_lengths"]
    adj = graph["adj"]

    raw_grad = [[0.0, 0.0, 0.0] if pinned[i] else list(gradient[i]) for i in range(n)]
    peak = [0.0] * n_comp
    free_count = [0] * n_comp
    for i, g in enumerate(raw_grad):
        cid = cids[i]
        m = max(abs(g[0]), abs(g[1]), abs(g[2]))
        if m > peak[cid]:
            peak[cid] = m
        if not pinned[i]:
            free_count[cid] += 1
    sq_sum = [0.0] * n_comp
    for i, g in enumerate(raw_grad):
        cid = cids[i]
        p = peak[cid] if peak[cid] > 0.0 else 1.0
        sq_sum[cid] += (g[0] / p) ** 2 + (g[1] / p) ** 2 + (g[2] / p) ** 2
    grad_rms = [
        max(peak[c] * math.sqrt(max(sq_sum[c] / max(free_count[c] * 3, 1), F32_TINY)), F32_TINY)
        for c in range(n_comp)
    ]

    feats: list[list[float]] = []
    for i in range(n):
        cid = cids[i]
        rms = grad_rms[cid]
        us = [max(math.exp(log_scale[cid][a]), F32_TINY) for a in range(3)]
        lg = [0.0, 0.0, 0.0] if pinned[i] else last_gradient[i]
        lu = [0.0, 0.0, 0.0] if pinned[i] else last_update[i]
        feats.append(
            [
                _soft_clip(raw_grad[i][0] / rms),
                _soft_clip(raw_grad[i][1] / rms),
                _soft_clip(raw_grad[i][2] / rms),
                _soft_clip(lg[0] / rms),
                _soft_clip(lg[1] / rms),
                _soft_clip(lg[2] / rms),
                _soft_clip(lu[0] / us[0]),
                _soft_clip(lu[1] / us[1]),
                _soft_clip(lu[2] / us[2]),
            ]
        )

    h = [[_silu(v) for v in row] for row in _linear(feats, weights, "encoder.0.weight", "encoder.0.bias")]
    h = _linear(h, weights, "encoder.2.weight", "encoder.2.bias")

    norm1 = _layer_norm(h, weights, "blocks.0.norm1.weight", "blocks.0.norm1.bias")
    nb_mean: list[list[float]] = []
    for i in range(n):
        nbs = adj[i]
        if not nbs:
            nb_mean.append([0.0] * NEDO_WIDTH)
        else:
            inv = 1.0 / len(nbs)
            nb_mean.append([sum(norm1[j][c] for j in nbs) * inv for c in range(NEDO_WIDTH)])
    proj = _linear(nb_mean, weights, "blocks.0.projection.weight", "blocks.0.projection.bias")
    h = [[h[i][c] + proj[i][c] for c in range(NEDO_WIDTH)] for i in range(n)]

    norm2 = _layer_norm(h, weights, "blocks.0.norm2.weight", "blocks.0.norm2.bias")
    mlp = [[_gelu(v) for v in row] for row in _linear(norm2, weights, "blocks.0.mlp.0.weight", "blocks.0.mlp.0.bias")]
    mlp = _linear(mlp, weights, "blocks.0.mlp.2.weight", "blocks.0.mlp.2.bias")
    h = [[h[i][c] + mlp[i][c] for c in range(NEDO_WIDTH)] for i in range(n)]

    out_h = _layer_norm(h, weights, "output_norm.weight", "output_norm.bias")

    dir_h = [[_silu(v) for v in row] for row in _linear(out_h, weights, "direction_head.0.weight", "direction_head.0.bias")]
    dir_raw = _linear(dir_h, weights, "direction_head.2.weight", "direction_head.2.bias")
    directions = [[math.tanh(v) for v in row] for row in dir_raw]

    pooled = [[0.0] * NEDO_WIDTH for _ in range(n_comp)]
    for i in range(n):
        cid = cids[i]
        for c in range(NEDO_WIDTH):
            pooled[cid][c] += out_h[i][c]
    for cid in range(n_comp):
        inv = 1.0 / max(clens[cid], 1)
        pooled[cid] = [v * inv for v in pooled[cid]]

    scl_h = [[_silu(v) for v in row] for row in _linear(pooled, weights, "scale_head.0.weight", "scale_head.0.bias")]
    scl_raw = _linear(scl_h, weights, "scale_head.2.weight", "scale_head.2.bias")

    new_log_scale: list[list[float]] = []
    alpha: list[float] = []
    for cid in range(n_comp):
        ctrl = [2.0 * math.tanh(scl_raw[cid][a] / 2.0) - 1.0 for a in range(3)]
        ls = [max(log_scale[cid][a] + ctrl[a], MIN_LOG_SCALE) for a in range(3)]
        new_log_scale.append(ls)
        alpha.append(math.exp((ls[0] + ls[1] + ls[2]) / 3.0))

    moves = [
        [math.exp(new_log_scale[cids[i]][a]) * directions[i][a] for a in range(3)]
        for i in range(n)
    ]
    return {
        "moves": moves,
        "directions": directions,
        "alpha": alpha,
        "log_scale": new_log_scale,
    }


def verify_codec_selftest() -> None:
    """Confirms NEDO0001 round-trip bit-exactness and malformed buffer rejection."""
    sample = [math.sin(i * 0.013) * 0.25 for i in range(NEDO_PARAM_COUNT)]
    blob = encode_nedo_weights(sample)
    assert len(blob) == NEDO_WEIGHTS_BYTES
    decoded = decode_nedo_weights(blob)
    re_blob = encode_nedo_weights(decoded)
    assert blob == re_blob, "NEDO0001 round-trip was not bit-exact"

    def expect_err(buf: bytes, label: str) -> None:
        try:
            decode_nedo_weights(buf)
        except ValueError:
            return
        raise AssertionError(f"expected ValueError for {label}")

    expect_err(blob[:16], "truncated header")
    expect_err(blob[:-4], "truncated payload")
    expect_err(blob + b"\x00", "trailing byte")
    expect_err(b"BADMAGIC" + blob[8:], "bad magic")
    for off, bad_val in [(8, 2), (12, NEDO_PARAM_COUNT - 1), (16, 12), (20, 48), (24, 2), (28, 3)]:
        expect_err(blob[:off] + struct.pack("<I", bad_val) + blob[off + 4 :], f"bad header @{off}")
    for bad_f in (float("nan"), float("inf"), float("-inf")):
        expect_err(
            blob[:NEDO_HEADER_BYTES] + struct.pack("<f", bad_f) + blob[NEDO_HEADER_BYTES + 4 :],
            f"non-finite {bad_f}",
        )


def _max_abs_diff_nested(a: Any, b: Any) -> float:
    if isinstance(a, (list, tuple)):
        return max((_max_abs_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
    return abs(float(a) - float(b))


def _check_finite_nested(val: Any, label: str) -> None:
    if isinstance(val, (list, tuple)):
        for item in val:
            _check_finite_nested(item, label)
    elif isinstance(val, bool):
        return
    elif isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            raise AssertionError(f"non-finite value in {label}: {val}")
    else:
        raise AssertionError(f"unexpected type in {label}: {type(val).__name__}")


def verify_dataset(dataset_path: str | pathlib.Path) -> None:
    """Validates an exported Savile JSON dataset schema, shapes, indices, and finiteness."""
    raw = json.loads(pathlib.Path(dataset_path).read_text())
    samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else [raw]
    assert samples, "dataset contains zero samples"
    required = [
        "x0",
        "inv_mass",
        "pinned",
        "edges",
        "weave_ids",
        "weave_u",
        "weave_v",
        "weave_soft",
        "hinge_ids",
        "hinge_k",
        "hinge_soft",
        "hinge_set",
        "hinge_n0",
    ]
    summary: list[str] = []
    for idx, s in enumerate(samples):
        name = s.get("name", f"sample_{idx}")
        for key in required:
            assert key in s, f"{name}: missing required key {key!r}"
            _check_finite_nested(s[key], f"{name}.{key}")
        nv = len(s["x0"])
        assert nv > 0, f"{name}: empty x0"
        assert len(s["inv_mass"]) == nv and len(s["pinned"]) == nv
        assert all(len(p) == 3 for p in s["x0"])
        assert any(s["pinned"]) and not all(s["pinned"]), f"{name}: expected mixed pinned/free verts"
        ne = len(s["edges"])
        nw = len(s["weave_ids"])
        nh = len(s["hinge_ids"])
        assert ne > 0 and nw > 0 and nh > 0, f"{name}: empty topology"
        assert all(len(e) == 2 and 0 <= e[0] < nv and 0 <= e[1] < nv for e in s["edges"])
        assert len(s["weave_u"]) == nw and len(s["weave_v"]) == nw and len(s["weave_soft"]) == nw
        assert all(len(t) == 3 and all(0 <= v < nv for v in t) for t in s["weave_ids"])
        assert (
            len(s["hinge_k"]) == nh
            and len(s["hinge_soft"]) == nh
            and len(s["hinge_set"]) == nh
            and len(s["hinge_n0"]) == nh
        )
        assert all(len(h) == 4 and all(0 <= v < nv for v in h) for h in s["hinge_ids"])
        if "v0" in s:
            assert len(s["v0"]) == nv and all(len(v) == 3 for v in s["v0"])
            _check_finite_nested(s["v0"], f"{name}.v0")
        if "gravity" in s:
            assert len(s["gravity"]) == 3
            _check_finite_nested(s["gravity"], f"{name}.gravity")
        if "drag" in s:
            _check_finite_nested(s["drag"], f"{name}.drag")
        if "body_verts" in s:
            nb = len(s["body_verts"])
            assert nb > 0 and len(s["body_normals"]) == nb and len(s["body_tris"]) > 0
            assert all(len(t) == 3 and all(0 <= v < nb for v in t) for t in s["body_tris"])
            _check_finite_nested(s["body_verts"], f"{name}.body_verts")
            _check_finite_nested(s["body_normals"], f"{name}.body_normals")
        graph = build_mesh_graph([(int(a), int(b)) for a, b in s["edges"]], nv)
        pin_cnt = sum(1 for p in s["pinned"] if p)
        summary.append(
            f"{name}: {nv}v {nw}w {nh}h {ne}e pinned={pin_cnt} comps={graph['num_components']}"
        )
    print(f"dataset verified ({len(samples)} samples): " + " | ".join(summary))


def verify_parity(fixture_path: str | pathlib.Path, tol: float = 1.0e-5) -> None:
    verify_codec_selftest()
    fx = load_parity_fixture(fixture_path)
    graph = build_mesh_graph(fx["edges"], fx["n_verts"])
    got = reference_forward_stdlib(
        fx["weights"],
        fx["gradient"],
        fx["last_gradient"],
        fx["last_update"],
        fx["log_scale"],
        fx["pinned"],
        graph,
    )
    diffs = {
        "moves": _max_abs_diff_nested(got["moves"], fx["expected_moves"]),
        "directions": _max_abs_diff_nested(got["directions"], fx["expected_directions"]),
        "alpha": _max_abs_diff_nested(got["alpha"], fx["expected_alpha"]),
        "log_scale": _max_abs_diff_nested(got["log_scale"], fx["expected_log_scale"]),
    }
    print(
        "stdlib parity max_abs_diff: "
        + " ".join(f"{k}={v:.3e}" for k, v in diffs.items())
        + f" (tol={tol:.1e})"
    )
    for k, v in diffs.items():
        if v >= tol:
            raise AssertionError(f"stdlib parity failed for {k}: {v:.3e} >= {tol:.1e}")

    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch not installed: skipped PyTorch module parity check (stdlib parity PASSED)")
        return

    net = build_torch_nedo_net()
    load_torch_weights(net, fx["weights"])
    net.eval()
    device = torch.device("cpu")
    with torch.no_grad():
        moves, dirs, alpha, new_ls = net(
            torch.tensor(fx["gradient"], dtype=torch.float32, device=device),
            torch.tensor(fx["last_gradient"], dtype=torch.float32, device=device),
            torch.tensor(fx["last_update"], dtype=torch.float32, device=device),
            torch.tensor(fx["log_scale"], dtype=torch.float32, device=device),
            torch.tensor(fx["pinned"], dtype=torch.bool, device=device),
            torch.tensor(graph["neighbors"], dtype=torch.long, device=device),
            torch.tensor(graph["row_ptr"], dtype=torch.long, device=device),
            torch.tensor(graph["component_ids"], dtype=torch.long, device=device),
            torch.tensor(graph["component_lengths"], dtype=torch.float32, device=device),
        )
    t_diffs = {
        "moves": _max_abs_diff_nested(moves.tolist(), fx["expected_moves"]),
        "directions": _max_abs_diff_nested(dirs.tolist(), fx["expected_directions"]),
        "alpha": _max_abs_diff_nested(alpha.tolist(), fx["expected_alpha"]),
        "log_scale": _max_abs_diff_nested(new_ls.tolist(), fx["expected_log_scale"]),
    }
    print(
        "torch parity max_abs_diff: "
        + " ".join(f"{k}={v:.3e}" for k, v in t_diffs.items())
        + f" (tol={tol:.1e})"
    )
    for k, v in t_diffs.items():
        if v >= tol:
            raise AssertionError(f"torch parity failed for {k}: {v:.3e} >= {tol:.1e}")


# ---------------------------------------------------------------------------
# PyTorch NedoNet & self-supervised Savile physics-energy trainer
# ---------------------------------------------------------------------------


def build_torch_nedo_net() -> Any:
    import torch
    import torch.nn as nn

    class MeanGraphBlock(nn.Module):
        def __init__(self, width: int = NEDO_WIDTH) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(width)
            self.projection = nn.Linear(width, width)
            self.norm2 = nn.LayerNorm(width)
            self.mlp = nn.Sequential(
                nn.Linear(width, 4 * width),
                nn.GELU(),
                nn.Linear(4 * width, width),
            )

        def forward(
            self, x: torch.Tensor, neighbors: torch.Tensor, row_ptr: torch.Tensor
        ) -> torch.Tensor:
            n = x.shape[0]
            h = self.norm1(x)
            deg = (row_ptr[1:] - row_ptr[:-1]).clamp(min=0)
            src_idx = torch.repeat_interleave(
                torch.arange(n, device=x.device, dtype=torch.long), deg
            )
            agg = torch.zeros_like(h)
            if neighbors.numel() > 0:
                agg.index_add_(0, src_idx, h[neighbors])
            inv_deg = torch.where(deg > 0, 1.0 / deg.to(h.dtype).clamp(min=1.0), 0.0)
            x = x + self.projection(agg * inv_deg.unsqueeze(-1))
            x = x + self.mlp(self.norm2(x))
            return x

    class NedoNet(nn.Module):
        def __init__(self, width: int = NEDO_WIDTH) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(NEDO_IN_FEATURES, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.blocks = nn.ModuleList([MeanGraphBlock(width)])
            self.output_norm = nn.LayerNorm(width)
            self.direction_head = nn.Sequential(
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, NEDO_OUT_FEATURES),
            )
            self.scale_head = nn.Sequential(
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, NEDO_OUT_FEATURES),
            )
            # Match `NedoNet::new_deterministic` zero-init final heads.
            nn.init.zeros_(self.direction_head[2].weight)
            nn.init.zeros_(self.direction_head[2].bias)
            nn.init.zeros_(self.scale_head[2].weight)
            nn.init.constant_(self.scale_head[2].bias, math.log(3.0))

        def forward(
            self,
            gradient: torch.Tensor,
            last_gradient: torch.Tensor,
            last_update: torch.Tensor,
            log_scale: torch.Tensor,
            pinned: torch.Tensor,
            neighbors: torch.Tensor,
            row_ptr: torch.Tensor,
            component_ids: torch.Tensor,
            component_lengths: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n_comp = log_scale.shape[0]
            mask = (~pinned).unsqueeze(-1).to(gradient.dtype)
            raw_grad = gradient * mask
            lg = last_gradient * mask
            lu = last_update * mask

            # Per-component RMS matching `component_free_rms` in `src/nedo.rs`.
            g_max = raw_grad.abs().amax(dim=-1)
            peak = torch.zeros(n_comp, dtype=gradient.dtype, device=gradient.device)
            peak.scatter_reduce_(0, component_ids, g_max, reduce="amax", include_self=True)
            safe_peak = torch.where(peak > 0.0, peak, torch.ones_like(peak))
            scaled = raw_grad / safe_peak[component_ids].unsqueeze(-1)
            sq_sum = torch.zeros(n_comp, dtype=gradient.dtype, device=gradient.device)
            sq_sum.index_add_(0, component_ids, (scaled * scaled).sum(dim=-1))
            free_cnt = torch.zeros(n_comp, dtype=gradient.dtype, device=gradient.device)
            free_cnt.index_add_(0, component_ids, (~pinned).to(gradient.dtype))
            mean_sq = (sq_sum / (free_cnt * 3.0).clamp(min=1.0)).clamp(min=F32_TINY)
            rms = (peak * torch.sqrt(mean_sq)).clamp(min=F32_TINY)

            v_rms = rms[component_ids].unsqueeze(-1)
            v_us = torch.exp(log_scale[component_ids]).clamp(min=F32_TINY)
            feats = torch.cat(
                [
                    10.0 * torch.tanh((raw_grad / v_rms) / 10.0),
                    10.0 * torch.tanh((lg / v_rms) / 10.0),
                    10.0 * torch.tanh((lu / v_us) / 10.0),
                ],
                dim=-1,
            )

            h = self.encoder(feats)
            for block in self.blocks:
                h = block(h, neighbors, row_ptr)
            h = self.output_norm(h)

            directions = torch.tanh(self.direction_head(h))
            pooled = torch.zeros(
                (n_comp, h.shape[-1]), dtype=h.dtype, device=h.device
            )
            pooled.index_add_(0, component_ids, h)
            pooled = pooled / component_lengths.clamp(min=1.0).unsqueeze(-1)

            ctrl = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0
            new_log_scale = (log_scale + ctrl).clamp(min=MIN_LOG_SCALE)
            alpha = torch.exp(new_log_scale.mean(dim=-1))
            moves = torch.exp(new_log_scale[component_ids]) * directions
            return moves, directions, alpha, new_log_scale

    return NedoNet()


def load_torch_weights(net: Any, weights: list[float]) -> None:
    import torch

    if len(weights) != NEDO_PARAM_COUNT:
        raise ValueError(f"expected {NEDO_PARAM_COUNT} weights, got {len(weights)}")
    state = dict(net.named_parameters())
    with torch.no_grad():
        for name, (start, end, shape) in LAYER_OFFSETS.items():
            tensor = torch.tensor(weights[start:end], dtype=torch.float32).reshape(shape)
            state[name].copy_(tensor)


def export_torch_weights(net: Any) -> list[float]:
    state = dict(net.named_parameters())
    flat: list[float] = []
    for name, shape in LAYER_SPEC:
        p = state[name].detach().to("cpu").float().contiguous()
        if tuple(p.shape) != shape:
            raise ValueError(f"shape mismatch for {name}: {tuple(p.shape)} != {shape}")
        flat.extend(p.view(-1).tolist())
    if len(flat) != NEDO_PARAM_COUNT:
        raise AssertionError(f"exported param count mismatch: {len(flat)}")
    return flat


def savile_energy_torch(
    x: Any,
    y_pred: Any,
    inv_mass: Any,
    dt: float,
    weave_ids: Any,
    weave_u: Any,
    weave_v: Any,
    weave_soft: Any,
    hinge_ids: Any,
    hinge_k: Any,
    hinge_soft: Any,
    hinge_set: Any,
    hinge_n0: Any,
) -> Any:
    """Exact Savile potential energy matching `energy_and_grad_f64` in `src/nedo.rs`."""
    import torch

    free = inv_mass > 0.0
    mass = torch.where(free, 1.0 / inv_mass.clamp(min=1.0e-12), torch.zeros_like(inv_mass))
    diff = x - y_pred
    e_inertia = 0.5 * (mass * (diff * diff).sum(dim=-1)).sum() / (dt * dt)

    e_stretch = torch.zeros((), dtype=x.dtype, device=x.device)
    e_shear = torch.zeros((), dtype=x.dtype, device=x.device)
    if weave_ids.numel() > 0:
        xa, xb, xc = x[weave_ids[:, 0]], x[weave_ids[:, 1]], x[weave_ids[:, 2]]
        e1, e2 = xb - xa, xc - xa
        fu = e1 * weave_u[:, 0:1] + e2 * weave_u[:, 1:2]
        fv = e1 * weave_v[:, 0:1] + e2 * weave_v[:, 1:2]
        for k, f in enumerate((fu, fv)):
            length = torch.linalg.norm(f, dim=-1)
            base_soft = weave_soft[:, k].clamp(min=1.0e-30)
            soft = torch.where(length < 1.0, base_soft * 3.0, base_soft)
            strain = length - 1.0
            e_stretch = e_stretch + 0.5 * ((strain * strain) / soft).sum()
        shear = (fu * fv).sum(dim=-1)
        k_uv = 1.0 / weave_soft[:, 2].clamp(min=1.0e-30)
        e_shear = 0.5 * (k_uv * shear * shear).sum()

    e_bend = torch.zeros((), dtype=x.dtype, device=x.device)
    if hinge_ids.numel() > 0:
        r = -hinge_n0 * hinge_set.unsqueeze(-1)
        for j in range(4):
            r = r + x[hinge_ids[:, j]] * hinge_k[:, j : j + 1]
        k_b = 1.0 / hinge_soft.clamp(min=1.0e-30)
        e_bend = 0.5 * (k_b * (r * r).sum(dim=-1)).sum()

    return e_inertia + e_stretch + e_shear + e_bend


def body_contact_penalty_stdlib(
    x: list[list[float]],
    body_verts: list[list[float]],
    body_normals: list[list[float]],
    pinned: list[bool],
    margin: float = 0.004,
    contact_radius: float = 0.06,
) -> tuple[float, int, float]:
    """Pure-stdlib mirror of `body_contact_penalty_torch` for CI selftests."""
    if not body_verts or not body_normals or margin <= 0.0 or contact_radius <= 0.0:
        return 0.0, 0, 0.0
    free_cnt = 0
    pen_sq_sum = 0.0
    pen_cnt = 0
    max_pen = 0.0
    rad_sq = contact_radius * contact_radius
    for i, p in enumerate(x):
        if pinned[i]:
            continue
        free_cnt += 1
        best_j = 0
        best_d2 = float("inf")
        for j, bv in enumerate(body_verts):
            dx, dy, dz = p[0] - bv[0], p[1] - bv[1], p[2] - bv[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_d2 >= rad_sq:
            continue
        bv = body_verts[best_j]
        bn = body_normals[best_j]
        nlen = math.sqrt(bn[0] * bn[0] + bn[1] * bn[1] + bn[2] * bn[2])
        if nlen < 1.0e-8:
            continue
        nx, ny, nz = bn[0] / nlen, bn[1] / nlen, bn[2] / nlen
        sd = (p[0] - bv[0]) * nx + (p[1] - bv[1]) * ny + (p[2] - bv[2]) * nz
        pen = margin - sd
        if pen > 0.0:
            pen_cnt += 1
            if pen > max_pen:
                max_pen = pen
            norm_pen = pen / margin
            pen_sq_sum += norm_pen * norm_pen
    if free_cnt == 0:
        return 0.0, 0, 0.0
    return pen_sq_sum / free_cnt, pen_cnt, max_pen


def body_contact_penalty_torch(
    x: Any,
    body_verts: Any,
    body_normals: Any,
    free_mask: Any,
    margin: float = 0.004,
    contact_radius: float = 0.06,
) -> tuple[Any, int, float]:
    """Differentiable one-sided tangent-plane repulsion using body verts/normals.

    Returns `(mean_normalized_pen_sq, penetrating_vert_count, max_pen_meters)`.
    The penalty is dimensionless (`(relu(margin - sd) / margin)^2` averaged over
    free cloth vertices) so it stays scale-invariant across soft and stiff fabrics.
    """
    import torch

    if body_verts is None or body_normals is None or body_verts.numel() == 0:
        return torch.zeros((), dtype=x.dtype, device=x.device), 0, 0.0
    with torch.no_grad():
        dists = torch.cdist(x, body_verts, p=2.0)
        nn_idx = torch.argmin(dists, dim=-1)
        nn_dist = dists.gather(1, nn_idx.unsqueeze(-1)).squeeze(-1)
        near = (nn_dist < contact_radius) & (free_mask.squeeze(-1) > 0.5)
    p_nn = body_verts[nn_idx]
    n_nn = body_normals[nn_idx]
    sd = ((x - p_nn) * n_nn).sum(dim=-1)
    pen = torch.relu(margin - sd) * near.to(x.dtype)
    norm_pen = pen / max(margin, 1.0e-6)
    denom = free_mask.sum().clamp(min=1.0)
    mean_pen_sq = (norm_pen * norm_pen).sum() / denom
    with torch.no_grad():
        pen_cnt = int((pen > 0.0).sum().item())
        max_pen = float(pen.max().item()) if pen.numel() > 0 else 0.0
    return mean_pen_sq, pen_cnt, max_pen


def project_body_torch(
    x: Any,
    body_verts: Any,
    body_normals: Any,
    free_mask: Any,
    margin: float = 0.004,
    contact_radius: float = 0.06,
    max_push: float = 0.05,
) -> Any:
    """Stop-grad post-frame pushout mirroring Savile's asymmetric body-wins DAT."""
    import torch

    if body_verts is None or body_normals is None or body_verts.numel() == 0:
        return x
    with torch.no_grad():
        dists = torch.cdist(x, body_verts, p=2.0)
        nn_idx = torch.argmin(dists, dim=-1)
        nn_dist = dists.gather(1, nn_idx.unsqueeze(-1)).squeeze(-1)
        near = (nn_dist < contact_radius) & (free_mask.squeeze(-1) > 0.5)
        p_nn = body_verts[nn_idx]
        n_nn = body_normals[nn_idx]
        sd = ((x - p_nn) * n_nn).sum(dim=-1)
        push = (torch.relu(margin - sd).clamp(max=max_push) * near.to(x.dtype)).unsqueeze(-1)
        return x + n_nn * push


def _make_synthetic_sheet(nx: int = 5, ny: int = 5, spacing: float = 0.04) -> dict[str, Any]:
    """Small synthetic jersey sheet purely for `--synthetic` trainer smoke testing."""
    x0: list[list[float]] = []
    inv_mass: list[float] = []
    pinned: list[bool] = []
    for iy in range(ny):
        for ix in range(nx):
            x0.append([ix * spacing, iy * spacing, 0.005 * math.sin(ix + iy)])
            is_pin = iy == ny - 1
            pinned.append(is_pin)
            inv_mass.append(0.0 if is_pin else 1.0 / (0.18 * spacing * spacing))

    def idx(ix: int, iy: int) -> int:
        return iy * nx + ix

    weave_ids: list[list[int]] = []
    weave_u: list[list[float]] = []
    weave_v: list[list[float]] = []
    weave_soft: list[list[float]] = []
    edge_tris: dict[tuple[int, int], list[tuple[int, float, float, float]]] = {}
    pull = [120.0, 180.0, 30.0]
    bend = 4.0e-6

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a, b, c, d = idx(ix, iy), idx(ix + 1, iy), idx(ix + 1, iy + 1), idx(ix, iy + 1)
            for t in ([a, b, c], [a, c, d]):
                q = [[x0[i][0], x0[i][1]] for i in t]
                e1 = [q[1][0] - q[0][0], q[1][1] - q[0][1]]
                e2 = [q[2][0] - q[0][0], q[2][1] - q[0][1]]
                det = e1[0] * e2[1] - e1[1] * e2[0]
                area = abs(det) * 0.5
                weave_ids.append(t)
                weave_u.append([e2[1] / det, -e1[1] / det])
                weave_v.append([-e2[0] / det, e1[0] / det])
                weave_soft.append([1.0 / (p * area) for p in pull])
                for k in range(3):
                    p0, p1, p2 = k, (k + 1) % 3, (k + 2) % 3
                    v1 = [q[p1][0] - q[p0][0], q[p1][1] - q[p0][1]]
                    v2 = [q[p2][0] - q[p0][0], q[p2][1] - q[p0][1]]
                    cot0 = (v1[0] * v2[0] + v1[1] * v2[1]) / max(abs(v1[0] * v2[1] - v1[1] * v2[0]), 1.0e-12)
                    u1 = [q[p0][0] - q[p1][0], q[p0][1] - q[p1][1]]
                    u2 = [q[p2][0] - q[p1][0], q[p2][1] - q[p1][1]]
                    cot1 = (u1[0] * u2[0] + u1[1] * u2[1]) / max(abs(u1[0] * u2[1] - u1[1] * u2[0]), 1.0e-12)
                    ia, ib = t[p0], t[p1]
                    key, ca, cb = ((ia, ib), cot0, cot1) if ia < ib else ((ib, ia), cot1, cot0)
                    edge_tris.setdefault(key, []).append((t[p2], ca, cb, area))

    edges = sorted(edge_tris.keys())
    hinge_ids: list[list[int]] = []
    hinge_k: list[list[float]] = []
    hinge_soft: list[float] = []
    hinge_set: list[float] = []
    hinge_n0: list[list[float]] = []
    for (ea, eb), two in sorted(edge_tris.items()):
        if len(two) == 2:
            (c, ca, cb, xa), (d, da, db, xb) = two
            hinge_ids.append([ea, eb, c, d])
            hinge_k.append([cb + db, ca + da, -(ca + cb), -(da + db)])
            hinge_soft.append((xa + xb) / (3.0 * bend))
            hinge_set.append(0.0)
            hinge_n0.append([0.0, 0.0, 1.0])

    return {
        "x0": x0,
        "inv_mass": inv_mass,
        "pinned": pinned,
        "edges": edges,
        "weave_ids": weave_ids,
        "weave_u": weave_u,
        "weave_v": weave_v,
        "weave_soft": weave_soft,
        "hinge_ids": hinge_ids,
        "hinge_k": hinge_k,
        "hinge_soft": hinge_soft,
        "hinge_set": hinge_set,
        "hinge_n0": hinge_n0,
    }


def _select_device(name: str) -> Any:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def normalize_energy_loss(e_next: float, e0: float, mode: str) -> float:
    """Scales implicit potential energy for balanced multi-garment training."""
    if mode == "normalized":
        return e_next / max(e0, 1.0e-12)
    if mode == "raw":
        return e_next
    raise ValueError(f"unknown loss_mode: {mode!r} (expected 'normalized' or 'raw')")


def ensure_finite_scalar(value: float, label: str) -> None:
    """Fails fast on NaN/Inf before Adam updates corrupt exported NEDO0001 weights."""
    if not math.isfinite(value):
        raise RuntimeError(
            f"non-finite {label}: {value} (aborting before optimizer step; "
            "omit --carry-log-scale or lower --lr if log_scale overflowed)"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Savile NedoNet codec, parity checker, and trainer")
    parser.add_argument("--verify-parity", metavar="FIXTURE", help="Verify NEDO0001 codec + NFIX0001 parity")
    parser.add_argument("--verify-data", metavar="JSON", help="Validate exported Savile dataset JSON (stdlib only)")
    parser.add_argument("--tol", type=float, default=1.0e-5, help="Max allowed abs diff for parity checks")
    parser.add_argument("--data", metavar="JSON", help="Exported Savile/foreplay-people mesh dataset JSON")
    parser.add_argument("--synthetic", action="store_true", help="Train on a tiny synthetic jersey sheet")
    parser.add_argument("--init-weights", metavar="BIN", help="Optional starting NEDO0001 weights")
    parser.add_argument("--export", metavar="BIN", help="Export final NEDO0001 weights to path")
    parser.add_argument("--checkpoint-dir", metavar="DIR", help="Directory for periodic NEDO0001 checkpoints")
    parser.add_argument("--save-every", type=int, default=100, help="Log/save checkpoint every N steps")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--rollout-frames", type=int, default=1, help="Sequential frames unrolled per step (detached between frames)")
    parser.add_argument("--carry-log-scale", action="store_true", help="Carry per-component log_scale across rollout frames (default: reset; unbounded log_scale can overflow float32)")
    parser.add_argument("--loss-mode", default="normalized", choices=["normalized", "raw"], help="Per-garment loss scaling (default: normalized E_r/E0)")
    parser.add_argument("--lr-schedule", default="cosine", choices=["cosine", "constant"], help="Learning-rate schedule (default: cosine)")
    parser.add_argument("--contact-weight", type=float, default=0.0, help="Weight on dimensionless body signed-distance repulsion loss (default: 0.0, disabled)")
    parser.add_argument("--contact-margin", type=float, default=0.004, help="Target clearance outside body surface in metres (default: 0.004)")
    parser.add_argument("--contact-radius", type=float, default=0.06, help="Activation distance to nearest body vertex in metres (default: 0.06)")
    parser.add_argument("--project-body", action="store_true", help="Project penetrating free vertices out along nearest body normal between rollout frames")
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=1070)
    parser.add_argument("--amp", action="store_true", help="Enable fp16 autocast on CUDA (default: fp32)")
    return parser


def verify_trainer_config_selftest() -> None:
    """Pure-stdlib smoke check for normalized loss scaling and rollout CLI defaults."""
    # Stiff linen (354.7 J) vs soft jersey (42.5 J): equal relative drop yields identical loss.
    assert abs(normalize_energy_loss(21.25, 42.5, "normalized") - 0.5) < 1.0e-12
    assert abs(normalize_energy_loss(177.35, 354.7, "normalized") - 0.5) < 1.0e-12
    # Near-zero E0 guard never divides by zero.
    assert math.isfinite(normalize_energy_loss(0.0, 0.0, "normalized"))
    assert normalize_energy_loss(12.5, 42.5, "raw") == 12.5
    try:
        normalize_energy_loss(1.0, 1.0, "bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid loss_mode")

    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.loss_mode == "normalized"
    assert defaults.lr_schedule == "cosine"
    assert defaults.rollout_frames == 1
    assert defaults.rounds == 8
    assert not defaults.carry_log_scale
    assert defaults.contact_weight == 0.0
    assert abs(defaults.contact_margin - 0.004) < 1.0e-12
    assert abs(defaults.contact_radius - 0.06) < 1.0e-12
    assert not defaults.project_body
    roll = parser.parse_args(
        [
            "--rollout-frames",
            "6",
            "--loss-mode",
            "raw",
            "--carry-log-scale",
            "--contact-weight",
            "0.5",
            "--contact-margin",
            "0.005",
            "--contact-radius",
            "0.08",
            "--project-body",
        ]
    )
    assert roll.rollout_frames == 6 and roll.loss_mode == "raw" and roll.carry_log_scale
    assert abs(roll.contact_weight - 0.5) < 1.0e-12 and roll.project_body
    assert abs(roll.contact_margin - 0.005) < 1.0e-12 and abs(roll.contact_radius - 0.08) < 1.0e-12
    # Pure-stdlib body-contact penalty checks:
    # outside > margin -> 0, pinned inside -> 0, beyond contact_radius -> 0, free inside -> >0.
    bv = [[0.0, 0.0, 0.0]]
    bn = [[0.0, 2.0, 0.0]]  # non-unit normal verifies defensive normalization
    p_out, c_out, m_out = body_contact_penalty_stdlib([[0.0, 0.01, 0.0]], bv, bn, [False], 0.004, 0.06)
    assert p_out == 0.0 and c_out == 0 and m_out == 0.0
    p_pin, c_pin, _ = body_contact_penalty_stdlib([[0.0, -0.01, 0.0]], bv, bn, [True], 0.004, 0.06)
    assert p_pin == 0.0 and c_pin == 0
    p_far, c_far, _ = body_contact_penalty_stdlib([[0.0, -0.20, 0.0]], bv, bn, [False], 0.004, 0.06)
    assert p_far == 0.0 and c_far == 0
    p_in, c_in, m_in = body_contact_penalty_stdlib([[0.0, -0.004, 0.0], [0.0, 0.02, 0.0]], bv, bn, [False, False], 0.004, 0.06)
    assert c_in == 1 and abs(m_in - 0.008) < 1.0e-12 and abs(p_in - 2.0) < 1.0e-12
    ensure_finite_scalar(0.5, "selftest")
    for bad_v in (float("nan"), float("inf"), float("-inf")):
        try:
            ensure_finite_scalar(bad_v, "selftest")
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"expected RuntimeError for non-finite {bad_v}")
    print(
        "trainer config selftest OK (loss_mode=normalized, lr_schedule=cosine, "
        "rollout_frames=1..N, body_contact_penalty=OK)"
    )


def train_self_supervised(args: argparse.Namespace) -> None:
    import torch

    if args.rollout_frames < 1:
        raise ValueError(f"--rollout-frames must be >= 1, got {args.rollout_frames}")
    if args.contact_weight < 0.0 or not math.isfinite(args.contact_weight):
        raise ValueError(f"--contact-weight must be finite and >= 0, got {args.contact_weight}")
    if args.contact_margin <= 0.0 or not math.isfinite(args.contact_margin):
        raise ValueError(f"--contact-margin must be finite and > 0, got {args.contact_margin}")
    if args.contact_radius <= 0.0 or not math.isfinite(args.contact_radius):
        raise ValueError(f"--contact-radius must be finite and > 0, got {args.contact_radius}")
    torch.manual_seed(args.seed)
    device = _select_device(args.device)
    print(
        f"training NedoNet ({NEDO_PARAM_COUNT} params) on device={device} "
        f"amp={args.amp} loss_mode={args.loss_mode} lr_schedule={args.lr_schedule} "
        f"rounds={args.rounds} rollout_frames={args.rollout_frames} "
        f"contact_weight={args.contact_weight} contact_margin={args.contact_margin} "
        f"contact_radius={args.contact_radius} project_body={args.project_body}"
    )

    if args.data:
        raw = json.loads(pathlib.Path(args.data).read_text())
        samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else [raw]
    elif args.synthetic:
        samples = [_make_synthetic_sheet()]
    else:
        raise ValueError("pass --data <exported_meshes.json> or --synthetic")

    prepared: list[dict[str, Any]] = []
    for s in samples:
        edges = [(int(a), int(b)) for a, b in s["edges"]]
        graph = build_mesh_graph(edges, len(s["x0"]))
        body_verts = None
        body_normals = None
        if "body_verts" in s and "body_normals" in s and s["body_verts"]:
            body_verts = torch.tensor(s["body_verts"], dtype=torch.float32, device=device)
            raw_bn = torch.tensor(s["body_normals"], dtype=torch.float32, device=device)
            bn_len = torch.linalg.norm(raw_bn, dim=-1, keepdim=True).clamp(min=1.0e-8)
            body_normals = raw_bn / bn_len
        elif args.contact_weight > 0.0 or args.project_body:
            print(
                f"warning: sample {s.get('name', 'sample')!r} has no body_verts/body_normals; "
                "body-contact penalty/projection skipped for this sample"
            )
        prepared.append(
            {
                "name": s.get("name", "sample"),
                "x0": torch.tensor(s["x0"], dtype=torch.float32, device=device),
                "v0": torch.tensor(
                    s.get("v0", [[0.0, 0.0, 0.0]] * len(s["x0"])),
                    dtype=torch.float32,
                    device=device,
                ),
                "gravity": torch.tensor(
                    s.get("gravity", [0.0, -9.81, 0.0]),
                    dtype=torch.float32,
                    device=device,
                ),
                "drag": float(s.get("drag", 0.0)),
                "dt": float(s.get("dt", args.dt)),
                "inv_mass": torch.tensor(s["inv_mass"], dtype=torch.float32, device=device),
                "pinned": torch.tensor(s["pinned"], dtype=torch.bool, device=device),
                "weave_ids": torch.tensor(s["weave_ids"], dtype=torch.long, device=device),
                "weave_u": torch.tensor(s["weave_u"], dtype=torch.float32, device=device),
                "weave_v": torch.tensor(s["weave_v"], dtype=torch.float32, device=device),
                "weave_soft": torch.tensor(s["weave_soft"], dtype=torch.float32, device=device),
                "hinge_ids": torch.tensor(s["hinge_ids"], dtype=torch.long, device=device),
                "hinge_k": torch.tensor(s["hinge_k"], dtype=torch.float32, device=device),
                "hinge_soft": torch.tensor(s["hinge_soft"], dtype=torch.float32, device=device),
                "hinge_set": torch.tensor(s["hinge_set"], dtype=torch.float32, device=device),
                "hinge_n0": torch.tensor(s["hinge_n0"], dtype=torch.float32, device=device),
                "body_verts": body_verts,
                "body_normals": body_normals,
                "neighbors": torch.tensor(graph["neighbors"], dtype=torch.long, device=device),
                "row_ptr": torch.tensor(graph["row_ptr"], dtype=torch.long, device=device),
                "component_ids": torch.tensor(graph["component_ids"], dtype=torch.long, device=device),
                "component_lengths": torch.tensor(graph["component_lengths"], dtype=torch.float32, device=device),
                "n_comp": graph["num_components"],
            }
        )

    net = build_torch_nedo_net().to(device)
    if args.init_weights:
        load_torch_weights(net, load_nedo_weights(args.init_weights))
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05
        )
        if args.lr_schedule == "cosine"
        else None
    )
    use_amp = bool(args.amp and device.type == "cuda")
    init_log_s = math.log(max(DEFAULT_INITIAL_SCALE, F32_TINY))

    ckpt_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        sample = prepared[(step - 1) % len(prepared)]
        free_mask = (~sample["pinned"]).unsqueeze(-1).float()
        x = sample["x0"].clone()
        v = sample["v0"].clone()
        dt_s = sample["dt"] if args.data else args.dt
        slow = math.exp(-sample["drag"] * dt_s)
        last_g = torch.zeros_like(x)
        last_dx = torch.zeros_like(x)
        log_scale = torch.full((sample["n_comp"], 3), init_log_s, dtype=torch.float32, device=device)

        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        last_ef = 0.0
        last_e0 = 0.0
        last_pen_cnt = 0
        last_max_pen = 0.0
        last_contact_loss = 0.0

        for frame in range(args.rollout_frames):
            x_start = x.detach()
            v_cur = v.detach()
            if frame > 0 and not args.carry_log_scale:
                log_scale = torch.full(
                    (sample["n_comp"], 3), init_log_s, dtype=torch.float32, device=device
                )
            else:
                log_scale = log_scale.detach()
            last_g = last_g.detach()
            last_dx = last_dx.detach()
            y_pred = x_start + free_mask * (
                v_cur * (dt_s * slow) + sample["gravity"] * (dt_s * dt_s)
            )
            with torch.no_grad():
                e0 = float(
                    savile_energy_torch(
                        x_start,
                        y_pred,
                        sample["inv_mass"],
                        dt_s,
                        sample["weave_ids"],
                        sample["weave_u"],
                        sample["weave_v"],
                        sample["weave_soft"],
                        sample["hinge_ids"],
                        sample["hinge_k"],
                        sample["hinge_soft"],
                        sample["hinge_set"],
                        sample["hinge_n0"],
                    )
                )
            ensure_finite_scalar(e0, f"step {step} [{sample['name']}] frame {frame} e0")
            e0_denom = max(e0, 1.0e-12)
            x_frame = x_start
            frame_loss = torch.zeros((), dtype=torch.float32, device=device)
            e_next_val = e0

            for _ in range(args.rounds):
                x_req = x_frame.detach().requires_grad_(True)
                # Energy and analytic gradient stay fp32 even when --amp is enabled
                # because stiff bending/stretch compliances overflow fp16.
                e = savile_energy_torch(
                    x_req,
                    y_pred,
                    sample["inv_mass"],
                    dt_s,
                    sample["weave_ids"],
                    sample["weave_u"],
                    sample["weave_v"],
                    sample["weave_soft"],
                    sample["hinge_ids"],
                    sample["hinge_k"],
                    sample["hinge_soft"],
                    sample["hinge_set"],
                    sample["hinge_n0"],
                )
                (grad,) = torch.autograd.grad(e, x_req, create_graph=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    moves, _dirs, _alpha, log_scale = net(
                        grad.detach(),
                        last_g,
                        last_dx,
                        log_scale,
                        sample["pinned"],
                        sample["neighbors"],
                        sample["row_ptr"],
                        sample["component_ids"],
                        sample["component_lengths"],
                    )
                dx = moves.float() * free_mask
                log_scale = log_scale.float()
                x_frame = x_frame + dx
                last_g = grad.detach()
                last_dx = dx
                e_next = savile_energy_torch(
                    x_frame,
                    y_pred,
                    sample["inv_mass"],
                    dt_s,
                    sample["weave_ids"],
                    sample["weave_u"],
                    sample["weave_v"],
                    sample["weave_soft"],
                    sample["hinge_ids"],
                    sample["hinge_k"],
                    sample["hinge_soft"],
                    sample["hinge_set"],
                    sample["hinge_n0"],
                )
                e_next_val = float(e_next.detach())
                ensure_finite_scalar(e_next_val, f"step {step} [{sample['name']}] frame {frame} e_next")
                scaled_e = (e_next / e0_denom) if args.loss_mode == "normalized" else e_next
                if sample["body_verts"] is not None and (args.contact_weight > 0.0 or args.project_body):
                    c_pen, pen_cnt, max_pen = body_contact_penalty_torch(
                        x_frame,
                        sample["body_verts"],
                        sample["body_normals"],
                        free_mask,
                        margin=args.contact_margin,
                        contact_radius=args.contact_radius,
                    )
                    c_val = float(c_pen.detach())
                    ensure_finite_scalar(c_val, f"step {step} [{sample['name']}] frame {frame} contact")
                    if args.contact_weight > 0.0:
                        scaled_e = scaled_e + args.contact_weight * c_pen
                    last_pen_cnt = pen_cnt
                    last_max_pen = max_pen
                    last_contact_loss = c_val
                frame_loss = frame_loss + scaled_e

            total_loss = total_loss + (frame_loss / args.rounds)
            x = x_frame.detach()
            if args.project_body and sample["body_verts"] is not None:
                x = project_body_torch(
                    x,
                    sample["body_verts"],
                    sample["body_normals"],
                    free_mask,
                    margin=args.contact_margin,
                    contact_radius=args.contact_radius,
                )
            v = ((x - x_start) / max(dt_s, 1.0e-8)) * free_mask
            last_e0 = e0
            last_ef = e_next_val

        loss = total_loss / args.rollout_frames
        ensure_finite_scalar(float(loss.detach()), f"step {step} [{sample['name']}] loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if step <= len(prepared) or step % max(1, args.save_every) == 0 or step == args.steps:
            extra = (
                f" pen={last_pen_cnt} max_pen_mm={last_max_pen * 1000.0:.2f} contact={last_contact_loss:.4e}"
                if (args.contact_weight > 0.0 or args.project_body)
                else ""
            )
            print(
                f"step {step:05d}/{args.steps} [{sample['name']}] "
                f"loss={float(loss.detach()):.6e} last_E={last_ef:.4f} (E0={last_e0:.4f}){extra}"
            )
        if ckpt_dir is not None and args.save_every > 0 and step % args.save_every == 0:
            ckpt_path = ckpt_dir / f"nedo_step_{step:05d}.bin"
            save_nedo_weights(ckpt_path, export_torch_weights(net))

    if args.export:
        save_nedo_weights(args.export, export_torch_weights(net))
        print(f"exported NEDO0001 weights to {args.export}")


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.verify_parity:
        verify_parity(args.verify_parity, tol=args.tol)
        return 0
    if args.verify_data:
        verify_dataset(args.verify_data)
        verify_trainer_config_selftest()
        return 0
    if args.data or args.synthetic:
        train_self_supervised(args)
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
