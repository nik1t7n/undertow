#!/usr/bin/env python3
"""D33: activation-aware (GPTQ / LDLQ style) affine group quantizer for H128-rotated cold experts.

The MSE fit (cold_quant.fit_affine) treats every weight error alike. What the model feels is the output error
E||(W - Wq) x||^2 = tr((W - Wq) H (W - Wq)^T) with H = E[x x^T]. GPTQ quantizes one input column at a time and
pushes each column's rounding error onto the columns not yet quantized, weighted by H^-1, so later columns absorb
it. With the H128 rotation already applied this is the incoherence + LDLQ recipe of QuIP. The output format is
unchanged (codes 0..2^bits-1, BF16 scale and bias per group of 64 along the input), so the kernels do not change.

Damping is the regularizer that matters: with 3.8K calibration tokens, damp 0.01 (the GPTQ paper default) fits the
calibration text (in-sample output error 0.011 vs 0.157 for MSE) but on prompts held out of the calibration it is
worse than MSE in some layers; damp 1.0 (H + mean(diag(H)) * I) was best in every tested layer on held-out prompts
(gate output error 0.037-0.058 vs 0.066-0.071 for MSE). See docs/d33_v2_cold_ssd.md.

Hessians come from a calibration dump of the reference model (engine env UNDERTOW_MOE_DUMP: per T=1 layer, the
routed experts and the MoE input x). Per expert:
  gate/up: H = (1 - w) * mean over routed tokens of x x^T + w * mean over all tokens of the layer, w = n0 / (n + n0)
  down:    h = silu(Wg x) * (Wu x) on the routed tokens with the reference weights; H = (1 - w) * mean h h^T +
           w * diag-mean * I (few routed tokens shrink it toward plain MSE)
"""
import struct
from pathlib import Path

import numpy as np

from cold_quant import fit_affine, _bf16_round, _bf16_to_f32


def load_dump(paths, hidden, top_k_hint=8):
    """Returns per-layer (X [N, hidden] float32, ids [N, k] int16)."""
    per = {}
    for p in paths:
        raw = Path(p).read_bytes()
        i = 0
        while i + 8 <= len(raw):
            l, k = struct.unpack_from("<ii", raw, i)
            i += 8
            ids = np.frombuffer(raw, dtype="<i4", count=k, offset=i); i += 4 * k
            i += 4 * k  # weights (unused)
            x = np.frombuffer(raw, dtype="<f4", count=hidden, offset=i); i += 4 * hidden
            per.setdefault(l, ([], []))
            per[l][0].append(x)
            per[l][1].append(ids.astype(np.int16))
    return {l: (np.stack(xs).astype(np.float32), np.stack(ii)) for l, (xs, ii) in per.items()}


def rotate_rows(X, H128):
    n, d = X.shape
    return (X.reshape(n, d // 128, 128) @ H128).reshape(n, d)


def gptq_affine(W, H, bits, gs=64, block=128, damp=1.0):
    """W [out, in] float32 (already rotated), H [in, in]. Returns (q uint8, s16, b16, deq)."""
    W = W.astype(np.float64).copy()
    out_d, in_d = W.shape
    H = H.astype(np.float64).copy()
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += np.eye(in_d) * (damp * np.mean(np.diag(H)))
    L = np.linalg.cholesky(H)
    Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv
    U = np.linalg.cholesky(Hinv).T  # upper Cholesky factor of H^-1 (GPTQ "Hinv")
    qmax = float((1 << bits) - 1)
    Q = np.zeros((out_d, in_d), dtype=np.uint8)
    S = np.zeros((out_d, in_d // gs), dtype=np.uint16)
    B = np.zeros((out_d, in_d // gs), dtype=np.uint16)
    deq = np.zeros((out_d, in_d), dtype=np.float32)
    for i1 in range(0, in_d, block):
        i2 = min(i1 + block, in_d)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        se = be = None
        for i in range(i2 - i1):
            col = i1 + i
            if col % gs == 0:
                # group parameters from the current (error-compensated) weights of this group
                _, s16, b16, _ = fit_affine(W1[:, i:i + gs].astype(np.float32), bits, gs, iters=8)
                g = col // gs
                S[:, g] = s16[:, 0]
                B[:, g] = b16[:, 0]
                se = _bf16_to_f32(s16[:, 0]).astype(np.float64)
                be = _bf16_to_f32(b16[:, 0]).astype(np.float64)
                inv = np.where(se > 0, 1.0 / np.where(se > 0, se, 1.0), 0.0)
            w = W1[:, i]
            q = np.clip(np.rint((w - be) * inv), 0.0, qmax)
            dq = q * se + be
            Q[:, col] = q.astype(np.uint8)
            deq[:, col] = dq
            d = U1[i, i]
            err = (w - dq) / d
            W1[:, i:] -= np.outer(err, U1[i, i:])
            E1[:, i] = err
        if i2 < in_d:
            W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q, S, B, deq


def expert_hessians(Xl_rot, Xl_raw, ids_l, e, H_layer, wg, wu, H128, n0=32.0):
    """Per-expert Hessians (rotated) for gate/up and down. wg/wu: reference (Q4 dequant) [inter, hidden] unrotated."""
    sel = np.nonzero((ids_l == e).any(axis=1))[0]
    n = len(sel)
    w = n0 / (n + n0)
    if n > 0:
        Xr = Xl_rot[sel].astype(np.float64)
        H_gu = (1.0 - w) * (Xr.T @ Xr) / n + w * H_layer
        xr = Xl_raw[sel]
        g = xr @ wg.T
        u = xr @ wu.T
        h = (g / (1.0 + np.exp(-g))) * u
        h = rotate_rows(h.astype(np.float32), H128).astype(np.float64)
        Hd = (h.T @ h) / n
        H_dn = (1.0 - w) * Hd + w * np.mean(np.diag(Hd)) * np.eye(Hd.shape[0])
    else:
        H_gu = H_layer
        H_dn = np.eye(wg.shape[0])
    return H_gu, H_dn, n
